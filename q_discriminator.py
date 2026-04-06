import pennylane as qml
import torch

# ── Architecture constants ───────────────────────────────────────────────────
# solver.py passes ax_tensor of shape (batch, 450):
#   bond matrix (9×9×5=405) + atom vector (9×5=45) flattened and concatenated
# We reshape to (batch, 45, 10) → 45 atom/bond slots, 10 features each
ATOM_NUM      = 45           # atom slots in molecular graph  (450 / 10 = 45)
SLOT_FEATURES = 10           # features per slot              (450 / 45 = 10)
N_QUBITS_L1   = 5            # qubits per L1 circuit  (2^5=32, pads 10→32)
N_QUBITS_L2   = 9            # qubits per L2 circuit  (2^9=512, pads 9→512)
N_QUBITS_L3   = 5            # qubits for L3 circuit  (2^5=32, pads 5→32)
N_L2_CIRCUITS = 5            # 45 L1 outputs → 5 groups of 9
N_LAYERS_L1   = 1
N_LAYERS_L2   = 3
N_LAYERS_L3   = 1

MEASURED_L1   = 2            # qubit index measured in L1
MEASURED_L2   = 7            # qubit index measured in L2

# ── Devices (always CPU — PennyLane default.qubit is CPU-only) ───────────────
dev_l1 = qml.device("default.qubit", wires=N_QUBITS_L1)
dev_l2 = qml.device("default.qubit", wires=N_QUBITS_L2)
dev_l3 = qml.device("default.qubit", wires=N_QUBITS_L3)


# ── L1: atom-level circuits (one per atom slot) ──────────────────────────────
@qml.qnode(dev_l1, interface="torch", diff_method="backprop")
def qnode_l1(inputs, weights):
    qml.templates.AmplitudeEmbedding(
        inputs, wires=range(N_QUBITS_L1), pad_with=0.001, normalize=True)
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS_L1))
    return [qml.expval(qml.PauliZ(wires=MEASURED_L1))]


# ── L2: molecule-level aggregation circuits ───────────────────────────────────
@qml.qnode(dev_l2, interface="torch", diff_method="backprop")
def qnode_l2(inputs, weights):
    qml.templates.AmplitudeEmbedding(
        inputs, wires=range(N_QUBITS_L2), pad_with=0.001, normalize=True)
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS_L2))
    return [qml.expval(qml.PauliZ(wires=MEASURED_L2))]


# ── L3: final discriminator scoring circuit ───────────────────────────────────
@qml.qnode(dev_l3, interface="torch", diff_method="backprop")
def qnode_l3(inputs, weights):
    qml.templates.AmplitudeEmbedding(
        inputs, wires=range(N_QUBITS_L3), pad_with=0.001, normalize=True)
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS_L3))
    return [qml.expval(qml.PauliZ(wires=i)) for i in [2, 3]]


# ── Weight shapes ─────────────────────────────────────────────────────────────
weight_shapes_l1 = {"weights": (N_LAYERS_L1, N_QUBITS_L1, 3)}
weight_shapes_l2 = {"weights": (N_LAYERS_L2, N_QUBITS_L2, 3)}
weight_shapes_l3 = {"weights": (N_LAYERS_L3, N_QUBITS_L3, 3)}


class HybridModel(torch.nn.Module):
    """
    3-stage hierarchical quantum discriminator for MolGAN.

    Input: flat molecular graph tensor (batch, 450)
           [upper-triangle bond matrix (405) + atom vector (45)]

    Internally reshaped to (batch, 45, 10):
      → 45 atom/bond slots, 10 features each.

    L1 : 45 independent 5-qubit circuits  — atom-level processing
         Each slot → AmplitudeEmbedding (pads 10→32) → StronglyEntangling
         Output: (batch, 45)  one expectation value per slot

    L2 : 5 parallel 9-qubit circuits     — molecule-level aggregation
         Groups of 9 L1 outputs → 9-qubit circuit
         Output: (batch, 5)  one expectation value per group

    L3 : 1 final 5-qubit circuit         — global discriminator score
         5 L2 outputs → 5-qubit circuit → 2 expectation values
         Output: (batch, 2) → Softmax → real/fake probabilities

    LAYER3=True  : full 3-stage hierarchy  (~1,095 learnable parameters)
    LAYER3=False : L1 + L2 only, 5 outputs (ablation / baseline comparison)

    Parameter count breakdown:
      L1: 45 circuits × (1 layer × 5 qubits × 3 angles) = 675 params
      L2:  5 circuits × (3 layers × 9 qubits × 3 angles) = 405 params
      L3:  1 circuit  × (1 layer  × 5 qubits × 3 angles) =  15 params
      Total (LAYER3=True): 1,095 parameters
    """

    def __init__(self, LAYER3=True):
        super().__init__()
        self.LAYER3 = LAYER3

        # L1: one circuit per atom/bond slot
        self.l1_circuits = torch.nn.ModuleList(
            [qml.qnn.TorchLayer(qnode_l1, weight_shapes_l1)
             for _ in range(ATOM_NUM)]
        )

        # L2: N_L2_CIRCUITS parallel aggregation circuits
        self.l2_circuits = torch.nn.ModuleList(
            [qml.qnn.TorchLayer(qnode_l2, weight_shapes_l2)
             for _ in range(N_L2_CIRCUITS)]
        )

        # L3: single final scoring circuit (only when LAYER3=True)
        if self.LAYER3:
            self.l3_circuit = qml.qnn.TorchLayer(qnode_l3, weight_shapes_l3)

        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x):
        """
        x: (batch, 450) — flat concatenated bond matrix + atom vector
        """
        batch = x.shape[0]

        # Reshape flat graph to per-slot features: (batch, 45, 10)
        x = x.view(batch, ATOM_NUM, SLOT_FEATURES)

        # ── L1: process each atom slot independently ──────────────────────
        # Unbind along slot dimension → 45 tensors of shape (batch, 10)
        slots = torch.unbind(x, dim=1)
        l1_outputs = [circ(slot) for circ, slot in
                      zip(self.l1_circuits, slots)]
        # Each l1 output: (batch, 1) → cat to (batch, 45)
        l1_out = torch.cat(l1_outputs, dim=1)

        # ── L2: aggregate L1 outputs in groups of 9 ──────────────────────
        # Split (batch, 45) → 5 tensors of (batch, 9)
        l2_chunks = l1_out.split(N_QUBITS_L2, dim=1)
        l2_outputs = [circ(chunk) for circ, chunk in
                      zip(self.l2_circuits, l2_chunks)]
        # Each l2 output: (batch, 1) → cat to (batch, 5)
        l2_out = torch.cat(l2_outputs, dim=1)

        # ── L3: final global scoring ──────────────────────────────────────
        if self.LAYER3:
            out = self.l3_circuit(l2_out)    # (batch, 2)
        else:
            out = l2_out                      # (batch, 5) for ablation

        return self.softmax(out)