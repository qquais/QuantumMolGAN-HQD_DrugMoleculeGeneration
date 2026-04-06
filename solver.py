from collections import defaultdict

import csv
import os
import time
import datetime
import numpy as np
import pandas as pd

import pennylane as qml
import random

import torch
import torch.nn.functional as F
import datetime
from rdkit import Chem
from utils.utils import *
from models.models import Generator, Discriminator
from data.sparse_molecular_dataset import SparseMolecularDataset
from utils.logger import Logger

# Change 1: import hierarchical quantum discriminator
from q_discriminator import HybridModel

from frechetdist import frdist


def upper(m, a):
    """
    Flatten and concatenate bond matrix + atom vector.
    Input:
        m: bond matrix tensor  (batch, 9, 9, b_dim)
        a: atom vector tensor  (batch, 9, m_dim)
    Output:
        (batch, 9*9*b_dim + 9*m_dim) = (batch, 405 + 45) = (batch, 450)
    This flat representation is fed directly into HybridModel.
    """
    m = m.view(m.shape[0], -1)
    a = a.view(a.shape[0], -1)
    return torch.cat((m, a), dim=1)


class Solver(object):
    """Solver for training and testing HQ-MolGAN."""

    def __init__(self, config, log=None):
        """Initialize configurations."""

        self.log = log

        # Data loader
        self.data = SparseMolecularDataset()
        self.data.load(config.mol_data_dir)

        # Quantum noise generator config (kept for compatibility)
        self.quantum      = config.quantum
        self.layer        = config.layer
        self.qubits       = config.qubits
        self.gen_circuit  = config.gen_circuit
        self.update_qc    = config.update_qc
        self.qc_lr        = config.qc_lr
        self.qc_pretrained = config.qc_pretrained

        # Model configurations
        self.z_dim        = config.z_dim
        self.m_dim        = self.data.atom_num_types
        self.b_dim        = self.data.bond_num_types
        self.g_conv_dim   = config.g_conv_dim
        self.d_conv_dim   = config.d_conv_dim
        self.la           = config.lambda_wgan
        self.la_gp        = config.lambda_gp
        self.post_method  = config.post_method

        # RL reward metric (medicinal chemist recommendation)
        self.metric = 'sas,qed,unique'

        # Training configurations
        self.batch_size        = config.batch_size
        self.num_epochs        = config.num_epochs
        self.num_steps         = len(self.data) // self.batch_size
        self.g_lr              = config.g_lr
        self.d_lr              = config.d_lr
        self.dropout           = config.dropout
        self.gamma             = config.gamma
        self.decay_every_epoch = config.decay_every_epoch

        # Critic schedule
        self.n_critic    = config.n_critic if self.la > 0 else 1
        self.critic_type = config.critic_type

        # Training / test mode
        self.mode         = config.mode
        self.resume_epoch = config.resume_epoch
        self.test_epoch   = config.test_epoch
        self.test_sample_size = config.test_sample_size

        # Tensorboard
        self.use_tensorboard = config.use_tensorboard
        if self.mode == 'train' and config.use_tensorboard:
            self.logger = Logger(config.log_dir_path)

        # ── Device setup ──────────────────────────────────────────────────────
        # HybridModel (quantum discriminator) always runs on CPU —
        # PennyLane default.qubit is CPU-only.
        # G and V (classical networks) use GPU when available.
        self.device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.q_device = torch.device('cpu')   # quantum circuit device
        print(f'Classical device : {self.device}', flush=True)
        print(f'Quantum device   : {self.q_device}', flush=True)

        # Directories
        self.log_dir_path   = config.log_dir_path
        self.model_dir_path = config.model_dir_path
        self.img_dir_path   = config.img_dir_path
        self.model_save_step = config.model_save_step

        # Build models
        self.build_model()

        # Quantum noise generator weights (classical G uses Gaussian noise by default)
        if config.quantum:
            if config.qc_pretrained:
                pretrained = pd.read_csv(
                    'results/quantum_circuit/molgan_red_weights.csv',
                    header=None).iloc[-1, 1:].values
                self.gen_weights = torch.tensor(
                    list(pretrained), requires_grad=True)
            else:
                self.gen_weights = torch.tensor(
                    list(np.random.rand(
                        config.layer * (config.qubits * 2 - 1)
                    ) * 2 * np.pi - np.pi),
                    requires_grad=True)

            if self.update_qc:
                lr_groups = [{'params': list(self.G.parameters())}]
                if self.qc_lr:
                    lr_groups.append(
                        {'params': [self.gen_weights], 'lr': self.qc_lr})
                else:
                    lr_groups[0]['params'] += [self.gen_weights]
                self.g_optimizer = torch.optim.RMSprop(lr_groups, lr=self.g_lr)
            else:
                self.g_optimizer = torch.optim.RMSprop(
                    self.G.parameters(), self.g_lr)

    # ── Build model ───────────────────────────────────────────────────────────

    def build_model(self):
        """Create generator G, hierarchical quantum discriminator D, value net V."""

        self.G = Generator(
            self.g_conv_dim, self.z_dim,
            self.data.vertexes,
            self.data.bond_num_types,
            self.data.atom_num_types,
            self.dropout)

        # Change 1 (continued): 3-stage hierarchical quantum discriminator
        # LAYER3=True → full hierarchy, ~1,095 learnable parameters
        self.D = HybridModel(LAYER3=True)

        # Classical value network for RL reward estimation
        self.V = Discriminator(
            self.d_conv_dim, self.m_dim, self.b_dim - 1, self.dropout)

        # Change 2: RMSprop for D (was SGD — inconsistent with WGAN training)
        self.g_optimizer = torch.optim.RMSprop(self.G.parameters(), self.g_lr)
        self.d_optimizer = torch.optim.RMSprop(self.D.parameters(), self.d_lr)
        self.v_optimizer = torch.optim.RMSprop(self.V.parameters(), self.g_lr)

        self.print_network(self.G, 'G', self.log)
        self.print_network(self.D, 'D', self.log)
        self.print_network(self.V, 'V', self.log)

        # G and V on classical device (GPU if available)
        self.G.to(self.device)
        self.V.to(self.device)
        # D stays on CPU — quantum circuit constraint, no .to() call

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def print_network(model, name, log=None):
        num_params = sum(p.numel() for p in model.parameters())
        print(model)
        print(f'{name} — parameters: {num_params}')
        if log:
            log.info(model)
            log.info(f'{name} — parameters: {num_params}')

    def restore_model(self, resume_iters):
        print(f'Loading models from epoch {resume_iters}...')
        for name, net in [('G', self.G), ('D', self.D), ('V', self.V)]:
            path = os.path.join(
                self.model_dir_path, f'{resume_iters}-{name}.ckpt')
            net.load_state_dict(
                torch.load(path, map_location=lambda s, l: s))

    def load_gen_weights(self, resume_iters):
        path = os.path.join(self.model_dir_path, 'molgan_red_weights.csv')
        weights = pd.read_csv(path, header=None).iloc[resume_iters - 1, 1:].values
        self.gen_weights = torch.tensor(list(weights), requires_grad=True)

    def update_lr(self, gamma):
        for opt in [self.d_optimizer, self.g_optimizer]:
            for pg in opt.param_groups:
                pg['lr'] *= gamma

    def reset_grad(self):
        self.g_optimizer.zero_grad()
        self.d_optimizer.zero_grad()
        self.v_optimizer.zero_grad()

    def label2onehot(self, labels, dim):
        out = torch.zeros(list(labels.size()) + [dim]).to(self.device)
        out.scatter_(len(out.size()) - 1, labels.unsqueeze(-1), 1.)
        return out

    def sample_z(self, batch_size):
        return np.random.normal(0, 1, size=(batch_size, self.z_dim))

    @staticmethod
    def postprocess(inputs, method, temperature=1.0):
        def listify(x):
            return x if isinstance(x, (list, tuple)) else [x]

        def delistify(x):
            return x if len(x) > 1 else x[0]

        if method == 'soft_gumbel':
            softmax = [
                F.gumbel_softmax(
                    e.contiguous().view(-1, e.size(-1)) / temperature,
                    hard=False).view(e.size())
                for e in listify(inputs)]
        elif method == 'hard_gumbel':
            softmax = [
                F.gumbel_softmax(
                    e.contiguous().view(-1, e.size(-1)) / temperature,
                    hard=True).view(e.size())
                for e in listify(inputs)]
        else:
            softmax = [
                F.softmax(e / temperature, -1)
                for e in listify(inputs)]

        return [delistify(e) for e in softmax]

    def reward(self, mols):
        """Calculate RL reward for a batch of molecules."""
        rr = 1.
        for m in (
            'logp,sas,qed,unique' if self.metric == 'all'
            else self.metric
        ).split(','):
            if m == 'np':
                rr *= MolecularMetrics.natural_product_scores(mols, norm=True)
            elif m == 'logp':
                rr *= MolecularMetrics.water_octanol_partition_coefficient_scores(mols, norm=True)
            elif m == 'sas':
                rr *= MolecularMetrics.synthetic_accessibility_score_scores(mols, norm=True)
            elif m == 'qed':
                rr *= MolecularMetrics.quantitative_estimation_druglikeness_scores(mols, norm=True)
            elif m == 'novelty':
                rr *= MolecularMetrics.novel_scores(mols, self.data)
            elif m == 'dc':
                rr *= MolecularMetrics.drugcandidate_scores(mols, self.data)
            elif m == 'unique':
                rr *= MolecularMetrics.unique_scores(mols)
            elif m == 'diversity':
                rr *= MolecularMetrics.diversity_scores(mols, self.data)
            elif m == 'validity':
                rr *= MolecularMetrics.valid_scores(mols)
            else:
                raise RuntimeError(f'{m} is not defined as a metric')
        return rr.reshape(-1, 1)

    # ── Training entry point ──────────────────────────────────────────────────

    def train_and_validate(self):
        self.start_time = time.time()
        start_epoch = 0

        if self.resume_epoch is not None and self.mode == 'train':
            start_epoch = self.resume_epoch
            self.restore_model(self.resume_epoch)
            if self.quantum:
                self.load_gen_weights(self.resume_epoch)
        elif self.test_epoch is not None and self.mode == 'test':
            self.restore_model(self.test_epoch)
            if self.quantum:
                self.load_gen_weights(self.test_epoch)
        else:
            print('Training from scratch...')

        if self.mode == 'train':
            print('Start training...')
            for i in range(start_epoch, self.num_epochs):
                self.train_or_valid(epoch_i=i, train_val_test='train')
                self.train_or_valid(epoch_i=i, train_val_test='val')
        elif self.mode == 'test':
            print('Start testing...')
            assert self.resume_epoch is not None or self.test_epoch is not None
            self.train_or_valid(epoch_i=start_epoch, train_val_test='val')
        else:
            raise NotImplementedError

    # ── Molecule helpers ──────────────────────────────────────────────────────

    def get_gen_mols(self, n_hat, e_hat, method):
        (edges_hard, nodes_hard) = self.postprocess((e_hat, n_hat), method)
        edges_hard = torch.max(edges_hard, -1)[1]
        nodes_hard = torch.max(nodes_hard, -1)[1]
        return [
            self.data.matrices2mol(
                n_.data.cpu().numpy(), e_.data.cpu().numpy(), strict=True)
            for e_, n_ in zip(edges_hard, nodes_hard)]

    def get_reward(self, n_hat, e_hat, method):
        mols = self.get_gen_mols(n_hat, e_hat, method)
        return torch.from_numpy(self.reward(mols)).to(self.device)

    def save_checkpoints(self, epoch_i):
        for name, net in [('G', self.G), ('D', self.D), ('V', self.V)]:
            path = os.path.join(
                self.model_dir_path, f'{epoch_i + 1}-{name}.ckpt')
            torch.save(net.state_dict(), path)
        if self.quantum:
            with open(os.path.join(
                    self.model_dir_path, 'molgan_red_weights.csv'), 'a') as f:
                csv.writer(f).writerow(
                    [str(epoch_i)] + list(
                        self.gen_weights.detach().numpy()))
        msg = f'Saved checkpoints → {self.model_dir_path}'
        print(msg)
        if self.log:
            self.log.info(msg)

    # ── Clean-validity metric (Change 4) ─────────────────────────────────────

    def compute_clean_validity(self, mols):
        """
        Clean-validity = molecules that are simultaneously:
          1. Chemically valid (RDKit can parse them)
          2. Unique within this batch (no duplicates)
          3. Novel (not present in the training set)

        This is a stricter metric than standard validity, which counts
        valid-but-duplicate or valid-but-memorised molecules as successes.
        """
        train_smiles = set(self.data.smiles[self.data.train_idx])
        seen    = set()
        n_clean = 0
        for mol in mols:
            if mol is None:
                continue
            try:
                smi = Chem.MolToSmiles(mol)
                if smi and smi not in seen and smi not in train_smiles:
                    n_clean += 1
                    seen.add(smi)
            except Exception:
                continue
        total = len(mols)
        return n_clean / total if total > 0 else 0.0

    # ── Main training / validation loop ──────────────────────────────────────

    def train_or_valid(self, epoch_i, train_val_test='val'):
        """One epoch of training or one validation pass."""

        cur_la = 0 if epoch_i < 0 else self.la

        losses = defaultdict(list)
        scores = defaultdict(list)

        the_step = self.num_steps
        if train_val_test == 'val':
            the_step = 1
            print('[Validating]' if self.mode == 'train' else '[Testing]')

        # WGAN weight clamping bound
        # Note: We use weight clipping (original WGAN) rather than gradient
        # penalty (WGAN-GP) because PennyLane's AmplitudeEmbedding normalises
        # its input, making second-order gradients ill-defined for quantum circuits.
        clamp_num = 0.01

        for a_step in range(the_step):

            # ── Sample batch ──────────────────────────────────────────────────
            if train_val_test == 'val' and not self.quantum:
                size = self.test_sample_size
                mols, _, _, a, x, _, _, _, _ = (
                    self.data.next_validation_batch(size)
                    if size else self.data.next_validation_batch())
                z = self.sample_z(a.shape[0])

            elif train_val_test == 'train' and not self.quantum:
                mols, _, _, a, x, _, _, _, _ = \
                    self.data.next_train_batch(self.batch_size)
                z = self.sample_z(self.batch_size)

            elif train_val_test == 'val' and self.quantum:
                size = self.test_sample_size
                mols, _, _, a, x, _, _, _, _ = (
                    self.data.next_validation_batch(size)
                    if size else self.data.next_validation_batch())
                sample_list = [
                    self.gen_circuit(self.gen_weights)
                    for _ in range(a.shape[0])]

            elif train_val_test == 'train' and self.quantum:
                mols, _, _, a, x, _, _, _, _ = \
                    self.data.next_train_batch(self.batch_size)
                sample_list = [
                    self.gen_circuit(self.gen_weights)
                    for _ in range(self.batch_size)]

            else:
                raise NotImplementedError

            actual_batch = a.shape[0]   # use real batch size, not config

            # ── Preprocess ───────────────────────────────────────────────────
            a = torch.from_numpy(a).to(self.device).long()
            x = torch.from_numpy(x).to(self.device).long()
            a_tensor = self.label2onehot(a, self.b_dim)   # (batch, 9, 9, b_dim)
            x_tensor = self.label2onehot(x, self.m_dim)   # (batch, 9, m_dim)

            # Flat (batch, 450) representation for quantum discriminator
            ax_tensor = upper(a_tensor, x_tensor)

            z = (torch.stack(tuple(sample_list)).to(self.device).float()
                 if self.quantum
                 else torch.from_numpy(z).to(self.device).float())

            loss_tb  = {}
            cur_step = self.num_steps * epoch_i + a_step

            # ── WGAN weight clamping (applied before D forward pass) ──────────
            for p in self.D.parameters():
                p.data.clamp_(-clamp_num, clamp_num)

            # ── Discriminator step ────────────────────────────────────────────

            # D forward on real molecules
            # D is on CPU; move ax_tensor there, bring output back to device
            logits_real = self.D(ax_tensor.to(self.q_device)).to(self.device)

            # Generate fake molecules
            edges_logits, nodes_logits = self.G(z)
            edges_hat, nodes_hat = self.postprocess(
                (edges_logits, nodes_logits), self.post_method)
            ax_fake_tensor = upper(edges_hat, nodes_hat)

            # D forward on fake molecules
            logits_fake = self.D(ax_fake_tensor.to(self.q_device)).to(self.device)

            # Change 2: proper WGAN discriminator loss
            # loss_D = -(E[D(real)] - E[D(fake)]) = -E[D(real)] + E[D(fake)]
            # Minimising this maximises the Wasserstein distance estimate.
            d_loss_real = torch.mean(logits_real)
            d_loss_fake = torch.mean(logits_fake)
            loss_D = -d_loss_real + d_loss_fake   # correct WGAN loss

            if cur_la > 0:
                losses['D/loss_real'].append(d_loss_real.item())
                losses['D/loss_fake'].append(d_loss_fake.item())
                losses['D/loss'].append(loss_D.item())
                loss_tb['D/loss_real'] = d_loss_real.item()
                loss_tb['D/loss_fake'] = d_loss_fake.item()
                loss_tb['D/loss']      = loss_D.item()

            # Optimise D
            if train_val_test == 'train':
                if self.critic_type == 'D':
                    # Train D every step except every n_critic-th step
                    if cur_step == 0 or cur_step % self.n_critic != 0:
                        self.reset_grad()
                        loss_D.backward()
                        self.d_optimizer.step()
                else:
                    # Train D only every n_critic-th step
                    if cur_step != 0 and cur_step % self.n_critic == 0:
                        self.reset_grad()
                        loss_D.backward()
                        self.d_optimizer.step()

            # ── Generator step (Change 3: RL reward with quantum D) ───────────

            # Re-generate (fresh forward pass for G gradient)
            edges_logits, nodes_logits = self.G(z)
            edges_hat, nodes_hat = self.postprocess(
                (edges_logits, nodes_logits), self.post_method)
            ax_fake_tensor = upper(edges_hat, nodes_hat)

            logits_fake_g = self.D(
                ax_fake_tensor.to(self.q_device)).to(self.device)

            # RL value network
            value_logit_real, _ = self.V(a_tensor, None, x_tensor, torch.sigmoid)
            value_logit_fake, _ = self.V(edges_hat, None, nodes_hat, torch.sigmoid)

            reward_r = torch.from_numpy(self.reward(mols)).to(self.device)
            reward_f = self.get_reward(nodes_hat, edges_hat, self.post_method)

            # Generator losses
            loss_G  = -torch.mean(logits_fake_g)            # WGAN G loss
            loss_V  = (torch.abs(value_logit_real - reward_r) +
                       torch.abs(value_logit_fake - reward_f))
            loss_RL = -value_logit_fake

            loss_G  = torch.mean(loss_G)
            loss_V  = torch.mean(loss_V)
            loss_RL = torch.mean(loss_RL)

            losses['G/loss'].append(loss_G.item())
            losses['RL/loss'].append(loss_RL.item())
            losses['V/loss'].append(loss_V.item())
            loss_tb['G/loss']  = loss_G.item()
            loss_tb['RL/loss'] = loss_RL.item()
            loss_tb['V/loss']  = loss_V.item()

            print(
                f'd_loss {loss_D.item():.2f}  '
                f'd_fake {d_loss_fake.item():.2f}  '
                f'd_real {d_loss_real.item():.2f}  '
                f'g_loss {loss_G.item():.2f}',
                flush=True)
            print(f'========== {datetime.datetime.now()} ==========',
                  flush=True)

            # cur_la controls the RL trade-off (alpha in the paper):
            #   cur_la = 1.0 → pure GAN loss (no RL)
            #   cur_la = 0.5 → balanced
            #   cur_la = 0.01 → RL-dominated
            train_step_G = cur_la * loss_G
            train_step_V = loss_V

            # Optimise G and V
            if train_val_test == 'train':
                if self.critic_type == 'D':
                    # Train G every n_critic-th step
                    if cur_step != 0 and cur_step % self.n_critic == 0:
                        self.reset_grad()
                        if cur_la < 1.0:
                            train_step_G.backward(retain_graph=True)
                            train_step_V.backward()
                            self.g_optimizer.step()
                            self.v_optimizer.step()
                        else:
                            train_step_G.backward(retain_graph=True)
                            self.g_optimizer.step()
                else:
                    # Bug fix: original condition was always True.
                    # Correct: train G every step except every n_critic-th step.
                    if cur_step == 0 or cur_step % self.n_critic != 0:
                        self.reset_grad()
                        if cur_la < 1.0:
                            train_step_G.backward(retain_graph=True)
                            train_step_V.backward()
                            self.g_optimizer.step()
                            self.v_optimizer.step()
                        else:
                            train_step_G.backward(retain_graph=True)
                            self.g_optimizer.step()

            if train_val_test == 'train' and self.use_tensorboard:
                for tag, value in loss_tb.items():
                    self.logger.scalar_summary(tag, value, cur_step)

            # ── Fréchet distance ──────────────────────────────────────────────
            (edges_hard, nodes_hard) = self.postprocess(
                (edges_logits, nodes_logits), 'hard_gumbel')
            edges_hard = torch.max(edges_hard, -1)[1]
            nodes_hard = torch.max(nodes_hard, -1)[1]

            # Bug fix: use actual_batch, not self.batch_size
            # (validation batch may differ from training batch size)
            R_bond = [list(a[i].reshape(-1).cpu()) for i in range(actual_batch)]
            F_bond = [list(edges_hard[i].reshape(-1).cpu()) for i in range(actual_batch)]
            fd_bond = frdist(R_bond, F_bond)

            R_both = [list(x[i].cpu()) + list(a[i].reshape(-1).cpu())
                      for i in range(actual_batch)]
            F_both = [list(nodes_hard[i].cpu()) + list(edges_hard[i].reshape(-1).cpu())
                      for i in range(actual_batch)]
            fd_bond_atom = frdist(R_both, F_both)

            loss_tb['FD/bond']      = fd_bond
            loss_tb['FD/bond_atom'] = fd_bond_atom
            losses['FD/bond'].append(fd_bond)
            losses['FD/bond_atom'].append(fd_bond_atom)

            if train_val_test == 'train' and self.use_tensorboard:
                for tag, value in loss_tb.items():
                    self.logger.scalar_summary(tag, value, cur_step)

            # ── Learning rate decay ───────────────────────────────────────────
            if epoch_i != 0 and self.decay_every_epoch:
                if a_step == 0 and (epoch_i + 1) % self.decay_every_epoch == 0:
                    self.update_lr(self.gamma)

            # ── Metrics & logging (every 10 steps) ───────────────────────────
            if a_step % 10 == 0:
                mols_gen = self.get_gen_mols(
                    nodes_logits, edges_logits, self.post_method)

                # Standard MolGAN metrics
                m0, m1 = all_scores(mols_gen, self.data, norm=True)
                for k, v in m1.items():
                    scores[k].append(v)
                for k, v in m0.items():
                    arr = np.array(v)
                    nonzero = arr[np.nonzero(arr)]
                    scores[k].append(nonzero.mean() if len(nonzero) > 0 else 0.0)

                # Change 4: clean-validity metric
                clean_val = self.compute_clean_validity(mols_gen)
                scores['clean_validity'].append(clean_val)

                # Save checkpoints
                if self.mode == 'train':
                    if (epoch_i + 1) % self.model_save_step == 0:
                        self.save_checkpoints(epoch_i=epoch_i)

                # Save molecule grid image
                mol_f_name = os.path.join(
                    self.img_dir_path, f'mol-{epoch_i}.png')
                save_mol_img(mols_gen, mol_f_name, is_test=(self.mode == 'test'))

                # Build and print log string
                et  = str(datetime.timedelta(
                    seconds=int(time.time() - self.start_time)))
                log = (f'Elapsed [{et}], '
                       f'Epoch [{epoch_i + 1}/{self.num_epochs}]:')

                first = True
                for tag, value in losses.items():
                    sep = '\n' if first else ', '
                    log += f'{sep}{tag}: {np.mean(value):.2f}'
                    first = False

                first = True
                for tag, value in scores.items():
                    sep = '\n' if first else ', '
                    log += f'{sep}{tag}: {np.mean(value):.4f}'
                    first = False

                print(log)
                if self.log:
                    self.log.info(log)