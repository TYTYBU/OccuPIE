import argparse
import logging
import h5py
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from scipy.stats import spearmanr, pearsonr
import gc

# Additional imports for plotting
import pandas as pd
from plotnine import *

# -----------------------------
# Custom ranking hinge loss
# -----------------------------
class RankingHingeLoss(tf.keras.losses.Loss):
    def __init__(self, margin=0.1, **kwargs):
        super().__init__(**kwargs)
        self.margin = margin

    def call(self, y_true, y_pred):
        # y_true, y_pred shape: (num_motifs,)
        # pairwise differences
        diff_pred = tf.expand_dims(y_pred, 1) - tf.expand_dims(y_pred, 0)  # (M,M)
        diff_true = tf.expand_dims(y_true, 1) - tf.expand_dims(y_true, 0)  # (M,M)
        P = tf.cast(diff_true > 0, tf.float32)
        losses = tf.maximum(0.0, self.margin - diff_pred) * P
        num_pairs = tf.reduce_sum(P) + 1e-8
        return tf.reduce_sum(losses) / num_pairs

# -----------------------------
# Build the read-level CNN
# -----------------------------
def create_model(input_shape,
                 filter_size=15,
                 conv_layers=3,
                 starting_filters=16,
                 dense_units=32,
                 dense_layers=2,
                 dropout_rate=0.25,
                 l2_reg_rate=0.01,
                 learn_rate=1e-4):
    l2_reg = tf.keras.regularizers.l2(l2_reg_rate)
    read_input = tf.keras.Input(shape=input_shape, name='read_matrix')

    x = read_input
    # Convolutional layers (kernel covers all 7 rows for first, then height 1)
    for i in range(conv_layers):
        filters = starting_filters * (2 ** i)
        if i == 0:
            # first layer spans all rows, no padding so height collapses to 1
            kernel = (input_shape[0], filter_size)
            pad = 'valid'
        else:
            # subsequent layers slide across width only, preserve height=1
            kernel = (1, filter_size)
            pad = 'same'
        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=kernel,
            padding=pad,
            kernel_regularizer=l2_reg
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPool2D(pool_size=(1,2))(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)

    x = tf.keras.layers.Flatten()(x)
    # Dense layers
    for i in range(dense_layers):
        units = int(dense_units / (2 ** i))
        x = tf.keras.layers.Dense(units, kernel_regularizer=l2_reg)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)

    read_logits = tf.keras.layers.Dense(3, name='read_logits')(x)
    read_prob   = tf.keras.layers.Softmax(name='read_prob')(read_logits)

    model = tf.keras.Model(inputs=read_input, outputs=read_prob, name='access_atac_model')
    model.optimizer = tf.keras.optimizers.Adam(learning_rate=learn_rate)
    return model

# -----------------------------
# Main training routine
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description='Train ACCESS-ATAC read/motif model.')
    parser.add_argument('h5_path', type=str, help='Path to HDF5 file with training/testing data')
    parser.add_argument('--batch_size', type=int, default=512) 
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--margin', type=float, default=0.001)
    parser.add_argument('--lambda_rank', type=float, default=1.0) 
    parser.add_argument('--lambda_read', type=float, default=1.0,
                        help='Weight for read-level loss; set to 0 to disable read loss')
    parser.add_argument('--filter_size', type=int, default=15)
    parser.add_argument('--conv_layers', type=int, default=3)
    parser.add_argument('--starting_filters', type=int, default=32)
    parser.add_argument('--dense_units', type=int, default=32)
    parser.add_argument('--dense_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.25)
    parser.add_argument('--l2', type=float, default=0.01)
    parser.add_argument('--corr', choices=['spearman', 'pearson'], default='spearman',
                        help='Correlation metric for motif-level evaluation and loss')
    parser.add_argument('--lr_patience', type=int, default=3,
                        help='Learning-rate reduction patience in epochs')
    parser.add_argument('--es_patience', type=int, default=12,
                        help='Early stopping patience in epochs')
    parser.add_argument('--lr_factor', type=float, default=0.5,
                        help='Factor to multiply learning rate on plateau')
    parser.add_argument('--lr_min', type=float, default=1e-6,
                        help='Minimum learning rate after reductions')
    parser.add_argument('--out_model', type=str, default='access_atac_model',
                        help='Prefix/path to save the trained model')
    parser.add_argument('--plot_out', type=str, default=None,
                        help='Filename for saving epoch metrics plot (PNG, PDF, etc.)')
    parser.add_argument('--read_epochs', type=int, default=20,
                        help='Number of epochs for read-only pretraining')
    parser.add_argument('--rank_epochs', type=int, default=20,
                        help='Number of epochs for rank-only training')
    args = parser.parse_args()

    logging.basicConfig(
        format='%(asctime)s %(levelname)-8s %(message)s',
        level=logging.INFO,
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    logging.info('Loading data from %s', args.h5_path)
    logging.info('[Training parameters] batch size: %d, read epochs: %d, rank epochs: %d, learning rate: %.2e',
                 args.batch_size, args.read_epochs, args.rank_epochs, args.lr)
    logging.info('[CNN parameters] filter size: %d, conv layers: %d, starting filters: %d, dense units: %d, dense layers: %d, dropout: %.2f, L2: %.2e',
                 args.filter_size, args.conv_layers, args.starting_filters, args.dense_units, args.dense_layers, args.dropout, args.l2)
    logging.info('[Loss parameters] corr: %s, margin: %.2e, lambda_read: %.2e, lambda_rank: %.2e',
                 args.corr, args.margin, args.lambda_read, args.lambda_rank)

    with h5py.File(args.h5_path, 'r') as hf:
        motif_base_oneHotMat_train = hf['motif_base_oneHotMat_train'][...].astype(np.float32) # shape: (n_motifs_with_reads, 4, 2*flank_len+1)
        read_emb_oneHotMat_train = hf['read_emb_oneHotMat_train'][...].astype(np.float32) # shape: (n_reads, 3, 2*flank_len+1)
        read_label_oneHotMat_train = hf['read_label_oneHotMat_train'][...].astype(np.float32) # shape: (n_reads, 3)
        motif_ids_train   = hf['read_motif_ids_train'][...].astype(np.int32) # shape: (n_reads,)
        chip_scores_train = hf['chip_scores_train'][...] # shape: (n_motifs_with_reads,)
        class_weights     = hf['class_weights'][...] # shape: (3,)

        motif_base_oneHotMat_test  = hf['motif_base_oneHotMat_test'][...].astype(np.float32) # shape: (n_motifs_with_reads, 4, 2*flank_len+1)
        read_emb_oneHotMat_test = hf['read_emb_oneHotMat_test'][...].astype(np.float32) # shape: (n_reads, 3, 2*flank_len+1)
        read_label_oneHotMat_test = hf['read_label_oneHotMat_test'][...].astype(np.float32) # shape: (n_reads, 3)
        motif_ids_test    = hf['read_motif_ids_test'][...].astype(np.int32) # shape: (n_reads,)
        chip_scores_test  = hf['chip_scores_test'][...] # shape: (n_motifs_with_reads,)

    # Combine base and embedding channels to create read-level inputs
    base_train = motif_base_oneHotMat_train[motif_ids_train]  # shape: (n_reads, 4, 2*flank_len+1)
    x_train = np.concatenate([base_train, read_emb_oneHotMat_train], axis=1)  # shape: (n_reads, 7, 2*flank_len+1)
    base_test = motif_base_oneHotMat_test[motif_ids_test]  # shape: (n_reads_test, 4, 2*flank_len+1)
    x_test = np.concatenate([base_test, read_emb_oneHotMat_test], axis=1)  # shape: (n_reads_test, 7, 2*flank_len+1)

    # Add convolution channel axis
    x_train = x_train[..., np.newaxis]
    x_test  = x_test[..., np.newaxis]

    # Prepare constants for motif-centric batching
    y_train = read_label_oneHotMat_train
    x_train_const = tf.constant(x_train, dtype=tf.float32)
    y_train_const = tf.constant(y_train, dtype=tf.float32)
    motif_ids_train_const = tf.constant(motif_ids_train, dtype=tf.int32)
    chip_scores_train_const = tf.constant(chip_scores_train, dtype=tf.float32)

    y_test = read_label_oneHotMat_test
    x_test_const = tf.constant(x_test, dtype=tf.float32)
    y_test_const = tf.constant(y_test, dtype=tf.float32)
    motif_ids_test_const = tf.constant(motif_ids_test, dtype=tf.int32)
    chip_scores_test_const = tf.constant(chip_scores_test, dtype=tf.float32)

    print(f'x_train_const shape: {x_train_const.shape}')
    print(f'y_train_const shape: {y_train_const.shape}')
    print(f'motif_ids_train_const shape: {motif_ids_train_const.shape}')
    print(f'chip_scores_train_const shape: {chip_scores_train_const.shape}')
    print(f'x_test_const shape: {x_test_const.shape}')
    print(f'y_test_const shape: {y_test_const.shape}')
    print(f'motif_ids_test_const shape: {motif_ids_test_const.shape}')
    print(f'chip_scores_test_const shape: {chip_scores_test_const.shape}')

    # Free memory of raw and intermediate NumPy arrays
    del motif_base_oneHotMat_train, motif_base_oneHotMat_test
    del read_emb_oneHotMat_train, read_emb_oneHotMat_test
    del read_label_oneHotMat_train, read_label_oneHotMat_test
    del base_train, base_test
    del x_train, x_test
    del y_train, y_test
    del motif_ids_train, motif_ids_test
    del chip_scores_train, chip_scores_test
    gc.collect()

    # Build RaggedTensors grouping reads/labels by motif
    reads_rt_all = tf.RaggedTensor.from_value_rowids(
        values=x_train_const,
        value_rowids=motif_ids_train_const,
        nrows=tf.shape(chip_scores_train_const)[0]
    )
    labels_rt_all = tf.RaggedTensor.from_value_rowids(
        values=y_train_const,
        value_rowids=motif_ids_train_const,
        nrows=tf.shape(chip_scores_train_const)[0]
    )

    # Split motifs into training and validation (20% val)
    num_motifs = chip_scores_train_const.shape[0]
    indices = np.arange(num_motifs)
    np.random.shuffle(indices)
    val_count = max(50, int(0.2 * num_motifs)) # at least 50 motifs for validation
    val_idx = indices[:val_count]
    train_idx = indices[val_count:]

    # Create datasets of motif index batches
    train_idx_ds = tf.data.Dataset.from_tensor_slices(train_idx).batch(args.batch_size)
    val_idx_ds   = tf.data.Dataset.from_tensor_slices(val_idx).batch(args.batch_size)

    # Map index batches to ragged motif batches via tf.gather
    train_ds = train_idx_ds.map(lambda mids: (
        tf.gather(reads_rt_all, mids),
        tf.gather(labels_rt_all, mids),
        tf.gather(chip_scores_train_const, mids)
    ))
    val_ds = val_idx_ds.map(lambda mids: (
        tf.gather(reads_rt_all, mids),
        tf.gather(labels_rt_all, mids),
        tf.gather(chip_scores_train_const, mids)
    ))

    # report training and validation set sizes
    logging.info('[Training set] motif count: %d', len(train_idx))
    logging.info('[Validation set] motif count: %d', len(val_idx))

    # Build model
    input_shape = x_train_const.shape[1:]
    model = create_model(
        input_shape,
        filter_size=args.filter_size,
        conv_layers=args.conv_layers,
        starting_filters=args.starting_filters,
        dense_units=args.dense_units,
        dense_layers=args.dense_layers,
        dropout_rate=args.dropout,
        l2_reg_rate=args.l2,
        learn_rate=args.lr
    )

    # report model summary
    model.summary()

    if args.corr == 'spearman':
        rank_loss_fn = RankingHingeLoss(margin=args.margin)
    else:
        rank_loss_fn = tf.keras.losses.MeanSquaredError()
    cce = tf.keras.losses.CategoricalCrossentropy(reduction=tf.keras.losses.Reduction.NONE)

    # Convert global vectors to tensors
    class_weights_const = tf.constant(class_weights, dtype=tf.float32)

    # Initialize early stopping trackers
    best_val_loss = np.inf

    # Lists to record per-epoch metrics for plotting
    f1_scores, corr_scores = [], []

    # -----------------------------
    # Phase 1: Read-only training
    # -----------------------------
    logging.info('Phase 1: Read-only training for %d epochs', args.read_epochs)

    # Track the last epoch of phase 1 (for early stopping boundary)
    phase1_last_epoch = 0

    # Reset learning rate and early-stopping trackers
    model.optimizer.learning_rate.assign(args.lr)
    best_val_loss = np.inf
    lr_bad_epochs = 0
    es_bad_epochs = 0

    for epoch in range(1, args.read_epochs + 1):
        total_loss = 0.0
        for step, (reads_rt, labels_rt, cs_batch) in enumerate(train_ds):
            with tf.GradientTape() as tape:
                flat_reads = reads_rt.flat_values
                flat_labels = labels_rt.flat_values
                read_prob = model(flat_reads, training=True)
                logging.info(f'step: {step}, flat_reads shape: {flat_reads.shape}')
                logging.info(f'step: {step}, flat_labels shape: {flat_labels.shape}')
                logging.info(f'step: {step}, read_prob shape: {read_prob.shape}')
                logging.info(f'step: {step}, cs_batch shape: {cs_batch.shape}')
                
                # read loss only
                sample_w = tf.reduce_sum(flat_labels * class_weights_const[tf.newaxis, :], axis=1)
                l_read = tf.keras.losses.categorical_crossentropy(flat_labels, read_prob)
                l_read = tf.reduce_mean(l_read * sample_w)
                loss = args.lambda_read * l_read  # only read loss

            grads = tape.gradient(loss, model.trainable_weights)
            model.optimizer.apply_gradients(zip(grads, model.trainable_weights))
            total_loss += loss.numpy()

        avg_loss = total_loss / (step + 1)
        logging.info('[Phase1 Epoch %d/%d] train_read_loss=%.4f', epoch, args.read_epochs, avg_loss)


        # Validation after Phase1 epoch
        val_read_losses = []
        all_true, all_pred = [], []
        all_m_true, all_m_pred = [], []
        for step, (reads_rt, labels_rt, cs_batch) in enumerate(val_ds):
            flat_reads = reads_rt.flat_values
            flat_labels = labels_rt.flat_values
            read_prob = model(flat_reads, training=False).numpy()
            logging.info(f'step: {step}, flat_reads shape: {flat_reads.shape}')
            logging.info(f'step: {step}, flat_labels shape: {flat_labels.shape}')
            logging.info(f'step: {step}, read_prob shape: {read_prob.shape}')
            logging.info(f'step: {step}, cs_batch shape: {cs_batch.shape}')

            # Read-level validation loss
            l_read_batch = tf.keras.losses.categorical_crossentropy(flat_labels, read_prob)
            sample_w_val = tf.reduce_sum(flat_labels * class_weights_const[tf.newaxis, :], axis=1)
            l_read_batch = tf.reduce_mean(l_read_batch * sample_w_val).numpy()
            val_read_losses.append(l_read_batch)

            # Read-level F1
            preds = np.argmax(read_prob, axis=1)
            trues = np.argmax(flat_labels, axis=1)
            all_pred.extend(preds.tolist())
            all_true.extend(trues.tolist())

            # Motif-level correlation
            bp = read_prob[:, 1]
            sids = reads_rt.value_rowids().numpy()
            motif_vals = np.array([bp[sids == i].mean() for i in range(cs_batch.shape[0])])
            for i, true_score in enumerate(cs_batch.numpy()):
                all_m_pred.append(float(motif_vals[i]))
                all_m_true.append(float(true_score))

        val_read_loss = np.mean(val_read_losses)
        val_f1 = f1_score(all_true, all_pred, average='weighted')
        if args.corr == 'spearman':
            corr_val, _ = spearmanr(all_m_pred, all_m_true)
        else:
            corr_val, _ = pearsonr(all_m_pred, all_m_true)
        logging.info(
            '[Phase1 Epoch %d/%d] val_read_loss=%.4f, F1=%.4f, Corr=%.4f',
            epoch, args.read_epochs, val_read_loss, val_f1, corr_val
        )
        f1_scores.append(val_f1)
        corr_scores.append(corr_val)

        # Update plot after this epoch if requested
        if args.plot_out:
            df_metrics = pd.DataFrame({
                'epoch': range(1, len(f1_scores) + 1),
                'F1': f1_scores,
                'Correlation': corr_scores
            })
            df_long = df_metrics.melt(id_vars='epoch', var_name='Metric', value_name='Value')
            p = (
                ggplot(df_long, aes(x='epoch', y='Value', color='Metric'))
                + geom_line()
                + geom_point()
                + geom_vline(xintercept=args.read_epochs, linetype='dashed')
                + labs(x='Epoch', y='Score', title=f'Phase1 Epoch {epoch} Metrics')
                + theme_minimal()
            )
            p.save(args.plot_out)
            logging.info('Updated plot for Phase1 epoch %d to %s', epoch, args.plot_out)

        # LR scheduling and early stopping
        if val_read_loss < best_val_loss:
            best_val_loss = val_read_loss
            lr_bad_epochs = 0
            es_bad_epochs = 0
        else:
            lr_bad_epochs += 1
            es_bad_epochs += 1

            # reduce learning rate if lr_bad_epochs exceeds lr_patience
            if lr_bad_epochs >= args.lr_patience:
                old_lr = model.optimizer.learning_rate.numpy()
                new_lr = max(old_lr * args.lr_factor, args.lr_min)
                model.optimizer.learning_rate.assign(new_lr)
                logging.info('Reduced LR (Phase1): %.2e -> %.2e', old_lr, new_lr)
                lr_bad_epochs = 0

            # early stopping if es_bad_epochs exceeds es_patience
            if es_bad_epochs >= args.es_patience:
                logging.info('Early stopping Phase1 at epoch %d', epoch)
                phase1_last_epoch = epoch
                break

    # If phase1_last_epoch was never set (no early stopping), set to last epoch completed
    if phase1_last_epoch == 0:
        phase1_last_epoch = epoch  # completed full phase1 without early stopping

    # -----------------------------
    # Phase 2: Rank-only training
    # -----------------------------
    logging.info('Phase 2: Rank-only training for %d epochs', args.rank_epochs)
    # Reset learning rate and early-stopping trackers
    model.optimizer.learning_rate.assign(args.lr)
    best_val_loss = np.inf
    lr_bad_epochs = 0
    es_bad_epochs = 0

    # phase1_last_epoch is in scope here for plotting

    for epoch in range(1, args.rank_epochs + 1):
        total_loss = 0.0
        for step, (reads_rt, labels_rt, cs_batch) in enumerate(train_ds):
            with tf.GradientTape() as tape:
                flat_reads = reads_rt.flat_values
                flat_labels = labels_rt.flat_values
                read_prob = model(flat_reads, training=True)

                # rank loss only
                bound_prob = read_prob[:, 1]
                segment_ids = reads_rt.value_rowids()
                motif_preds = tf.math.unsorted_segment_mean(bound_prob, segment_ids,
                                                            num_segments=tf.shape(reads_rt)[0])
                l_rank = rank_loss_fn(cs_batch, motif_preds) * 100
                loss = args.lambda_rank * l_rank  # only rank loss

            grads = tape.gradient(loss, model.trainable_weights)
            model.optimizer.apply_gradients(zip(grads, model.trainable_weights))
            total_loss += loss.numpy()

        avg_loss = total_loss / (step + 1)
        logging.info('[Phase2 Epoch %d/%d] train_rank_loss=%.4f', epoch, args.rank_epochs, avg_loss)


        # Validation after Phase2 epoch
        val_rank_losses = []
        all_true, all_pred = [], []
        all_m_true, all_m_pred = [], []
        for step, (reads_rt, labels_rt, cs_batch) in enumerate(val_ds):
            flat_reads = reads_rt.flat_values
            flat_labels = labels_rt.flat_values
            read_prob = model(flat_reads, training=False).numpy()

            # Rank validation loss
            bp = read_prob[:, 1]
            sids = reads_rt.value_rowids()
            motif_vals = tf.math.unsorted_segment_mean(bp, sids, num_segments=tf.shape(reads_rt)[0]).numpy()
            if args.corr == 'spearman':
                l_rank_batch = rank_loss_fn(cs_batch, motif_vals) * 100
            else:
                l_rank_batch = rank_loss_fn(cs_batch, motif_vals).numpy()
            val_rank_losses.append(float(l_rank_batch))

            # Read-level F1
            preds = np.argmax(read_prob, axis=1)
            trues = np.argmax(flat_labels, axis=1)
            all_pred.extend(preds.tolist())
            all_true.extend(trues.tolist())

            # Motif-level correlation
            for i, true_score in enumerate(cs_batch.numpy()):
                all_m_pred.append(float(motif_vals[i]))
                all_m_true.append(float(true_score))

        val_rank_loss = np.mean(val_rank_losses)
        val_f1 = f1_score(all_true, all_pred, average='weighted')
        if args.corr == 'spearman':
            corr_val, _ = spearmanr(all_m_pred, all_m_true)
        else:
            corr_val, _ = pearsonr(all_m_pred, all_m_true)
        logging.info(
            '[Phase2 Epoch %d/%d] val_rank_loss=%.4f, F1=%.4f, Corr=%.4f',
            epoch, args.rank_epochs, val_rank_loss, val_f1, corr_val
        )
        f1_scores.append(val_f1)
        corr_scores.append(corr_val)
        # Update plot after this epoch if requested
        if args.plot_out:
            df_metrics = pd.DataFrame({
                'epoch': range(1, len(f1_scores) + 1),
                'F1': f1_scores,
                'Correlation': corr_scores
            })
            df_long = df_metrics.melt(id_vars='epoch', var_name='Metric', value_name='Value')
            p = (
                ggplot(df_long, aes(x='epoch', y='Value', color='Metric'))
                + geom_line()
                + geom_point()
                + geom_vline(xintercept=phase1_last_epoch, linetype='dashed')
                + labs(x='Epoch', y='Score', title=f'Phase2 Epoch {epoch} Metrics')
                + theme_minimal()
            )
            p.save(args.plot_out)
            logging.info('Updated plot for Phase2 epoch %d to %s', epoch, args.plot_out)

        # LR scheduling and early stopping
        if val_rank_loss < best_val_loss:
            best_val_loss = val_rank_loss
            lr_bad_epochs = 0
            es_bad_epochs = 0
        else:
            lr_bad_epochs += 1
            es_bad_epochs += 1

            # reduce learning rate if lr_bad_epochs exceeds lr_patience
            if lr_bad_epochs >= args.lr_patience:
                old_lr = model.optimizer.learning_rate.numpy()
                new_lr = max(old_lr * args.lr_factor, args.lr_min)
                model.optimizer.learning_rate.assign(new_lr)
                logging.info('Reduced LR (Phase2): %.2e -> %.2e', old_lr, new_lr)
                lr_bad_epochs = 0

            # early stopping if es_bad_epochs exceeds es_patience
            if es_bad_epochs >= args.es_patience:
                logging.info('Early stopping Phase2 at epoch %d', epoch)
                break

    # Evaluation on test set
    logging.info('Evaluating on test set...')
    read_prob_test = model.predict(x_test_const, batch_size=args.batch_size)
    # Read-level F1
    y_test_class  = np.argmax(y_test_const, axis=1)
    y_pred_class  = np.argmax(read_prob_test, axis=1)
    f1 = f1_score(y_test_class, y_pred_class, average='weighted')
    logging.info('Test read-level F1 (weighted)=%.3f', f1)
    # Motif-level correlation
    bound_prob_test = read_prob_test[:, 1]
    num_motifs_test = chip_scores_test_const.shape[0]
    motif_preds_test = np.zeros(num_motifs_test, dtype=float)
    counts = np.zeros(num_motifs_test, dtype=int)
    for prob, mid in zip(bound_prob_test, motif_ids_test_const):
        motif_preds_test[mid] += prob
        counts[mid] += 1
    motif_preds_test = motif_preds_test / counts
    if args.corr == 'spearman':
        corr_test, pval = spearmanr(motif_preds_test, chip_scores_test_const.numpy())
        logging.info('Test motif-level Spearman r=%.3f p=%.2e', corr_test, pval)
    else:
        corr_test, pval = pearsonr(motif_preds_test, chip_scores_test_const.numpy())
        logging.info('Test motif-level Pearson r=%.3f p=%.2e', corr_test, pval)

    # Plot epoch metrics if requested
    if args.plot_out:
        # Prepare DataFrame
        df_metrics = pd.DataFrame({
            'epoch': range(1, len(f1_scores)+1),
            'F1': f1_scores,
            'Correlation': corr_scores
        })
        df_long = df_metrics.melt(id_vars='epoch', var_name='Metric', value_name='Value')
        # Build plot
        p = (
            ggplot(df_long, aes(x='epoch', y='Value', color='Metric'))
            + geom_line()
            + geom_point()
            + geom_vline(xintercept=phase1_last_epoch, linetype='dashed')
            + labs(x='Epoch', y='Score', title='Per-Epoch F1 and Correlation')
            + theme_minimal()
        )
        # Save to file
        p.save(args.plot_out)
        logging.info('Saved epoch metrics plot to %s', args.plot_out)

    # Save the trained model with extension check
    # Ensure valid Keras save extension
    save_path = args.out_model
    if not save_path.endswith(('.h5', '.keras')):
        save_path += '.h5'
    model.save(save_path)
    logging.info('Model saved to %s', save_path)

if __name__ == '__main__':
    main()
