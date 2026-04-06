import pennylane as qml
import torch

# ── Architecture constants ──────────────────────────────────────────
ATOM_NUM       = 45          # atom slots in the molecular graph
N_QUBITS_L1   = 5           # qubits per L1 circuit (one per atom slot)
N_QUBITS_L2   = 9           # qubits per L2 circuit
N_QUBITS_L3   = 5           # qubits for final L3 circuit
N_L2_CIRCUITS = 5           # number of L2 circuits  (45 / 9 = 5)
N_LAYERS_L1   = 1
N_LAYERS_L2   = 3
N_LAYERS_L3   = 1

MEASURED_L1   = 2            # which qubit to measure in L1
MEASURED_L2   = 7            # which qubit to measure in L2

# ── Devices ─────────────────────────────────────────────────────────
dev_l1 = qml.device("default.qubit", wires=N_QUBITS_L1)
dev_l2 = qml.device("default.qubit", wires=N_QUBITS_L2)
dev_l3 = qml.device("default.qubit", wires=N_QUBITS_L3)

# ── L1: atom-level circuits (one per atom slot) ──────────────────────
@qml.qnode(dev_l1, interface="torch", diff_method="backprop")
def qnode_l1(inputs, weights):
    qml.templates.AmplitudeEmbedding(
        inputs, wires=range(N_QUBITS_L1), pad_with=0.001, normalize=True)
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS_L1))
    return [qml.expval(qml.PauliZ(wires=MEASURED_L1))]

# ── L2: molecule-level aggregation circuits ──────────────────────────
@qml.qnode(dev_l2, interface="torch", diff_method="backprop")
def qnode_l2(inputs, weights):
    qml.templates.AmplitudeEmbedding(
        inputs, wires=range(N_QUBITS_L2), pad_with=0.001, normalize=True)
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS_L2))
    return [qml.expval(qml.PauliZ(wires=MEASURED_L2))]

# ── L3: final scoring circuit ────────────────────────────────────────
@qml.qnode(dev_l3, interface="torch", diff_method="backprop")
def qnode_l3(inputs, weights):
    qml.templates.AmplitudeEmbedding(
        inputs, wires=range(N_QUBITS_L3), pad_with=0.001, normalize=True)
    qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS_L3))
    return [qml.expval(qml.PauliZ(wires=i)) for i in [2, 3]]

# ── Weight shapes ────────────────────────────────────────────────────
weight_shapes_l1 = {"weights": (N_LAYERS_L1, N_QUBITS_L1, 3)}
weight_shapes_l2 = {"weights": (N_LAYERS_L2, N_QUBITS_L2, 3)}
weight_shapes_l3 = {"weights": (N_LAYERS_L3, N_QUBITS_L3, 3)}


class HybridModel(torch.nn.Module):
    """
    3-stage hierarchical quantum discriminator.

    L1 : ATOM_NUM independent 5-qubit circuits — atom-level processing
    L2 : N_L2_CIRCUITS parallel 9-qubit circuits — molecule-level aggregation
    L3 : 1 final 5-qubit circuit — global discriminator score

    LAYER3=True  →  full 3-stage hierarchy  (~1,095 learnable parameters)
    LAYER3=False →  L1 + L2 only            (ablation / baseline comparison)
    """

    def __init__(self, LAYER3=True):
        super().__init__()
        self.LAYER3 = LAYER3

        # L1: one circuit per atom slot
        self.l1_circuits = torch.nn.ModuleList(
            [qml.qnn.TorchLayer(qnode_l1, weight_shapes_l1)
             for _ in range(ATOM_NUM)]
        )

        # L2: N_L2_CIRCUITS parallel circuits
        self.l2_circuits = torch.nn.ModuleList(
            [qml.qnn.TorchLayer(qnode_l2, weight_shapes_l2)
             for _ in range(N_L2_CIRCUITS)]
        )

        # L3: single final circuit (only when LAYER3=True)
        if self.LAYER3:
            self.l3_circuit = qml.qnn.TorchLayer(qnode_l3, weight_shapes_l3)

        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x):
        # x shape: (batch, ATOM_NUM)  — flattened molecular graph
        x = torch.split(x, 1, dim=1)   # split into ATOM_NUM chunks of size 1

        # ── L1: process each atom slot independently ─────────────────
        l1_out = None
        for i, circuit in enumerate(self.l1_circuits):
            out = circuit(x[i])                         # (batch, 1, 1)
            l1_out = out if i == 0 else torch.cat([l1_out, out], dim=2)

        x = torch.squeeze(l1_out, 1)                   # (batch, ATOM_NUM)

        # ── L2: aggregate in groups of 9 ─────────────────────────────
        x_chunks = torch.split(x, N_QUBITS_L2, dim=1) # 5 chunks of 9
        l2_outs = [circ(chunk)
                   for circ, chunk in zip(self.l2_circuits, x_chunks)]
        x = torch.cat(l2_outs, dim=1)                  # (batch, 5)

        # ── L3: final scoring ─────────────────────────────────────────
        if self.LAYER3:
            x = self.l3_circuit(x)                     # (batch, 2)

        return self.softmax(x)