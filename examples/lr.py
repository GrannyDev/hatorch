import re
import matplotlib.pyplot as plt

# Option 1: Read logs from a file
# with open("log.txt", "r") as f:
#     log_lines = f.readlines()

# Option 2: Use a multiline string (for demonstration)
log_text = """
[2025-04-09 17:59:21] [INFO] [device:get_device:7] NVIDIA RTX 2000 Ada Generation Laptop GPU with 7.76 GB memory
[2025-04-09 17:59:21] [INFO] [model:log_model_info:36] Loaded ResNet20 model with pretrained weights on cuda:0
[2025-04-09 17:59:21] [INFO] [modelQuantizer:quantize_model:37] Quantized Linear layer 22 of ResNet20
[2025-04-09 17:59:21] [INFO] [modelQuantizer:quantize_model:44] Quantized 1 Linear layers and 21 Conv2d layers of ResNet20
[2025-04-09 17:59:22] [INFO] [trainer:train:105] Entering training mode... for 30 epochs
[2025-04-09 17:59:22] [INFO] [trainer:train:112] Creating file log_int4_cosine_90.csv
[2025-04-09 17:59:22] [INFO] [trainer:train:114] File log_int4_cosine_90.csv already exists. Overwriting it.
[2025-04-09 17:59:22] [INFO] [trainer:train:119] Learning rate: 0.01
Epoch 1/30. Loss: 0.8032: 100%|██████████| 391/391 [00:10<00:00, 36.52it/s]
[2025-04-09 17:59:32] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:01<00:00, 76.99it/s]
Accuracy of the network on test images: 68.89 %
[2025-04-09 17:59:33] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 17:59:33] [INFO] [trainer:train:119] Learning rate: 0.00024471741852423234
Epoch 2/30. Loss: 0.8262: 100%|██████████| 391/391 [00:10<00:00, 35.85it/s]
[2025-04-09 17:59:44] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 82.99it/s]
Accuracy of the network on test images: 69.31 %
[2025-04-09 17:59:45] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 17:59:45] [INFO] [trainer:train:119] Learning rate: 0.009045084971874203
Epoch 3/30. Loss: 0.7116: 100%|██████████| 391/391 [00:10<00:00, 38.18it/s]
[2025-04-09 17:59:55] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.96it/s]
[2025-04-09 17:59:56] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 17:59:56] [INFO] [trainer:train:119] Learning rate: 0.0020610737385379735
Epoch 4/30. Loss: 0.7115684747695923:   0%|          | 0/391 [00:00<?, ?it/s]Accuracy of the network on test images: 70.00 %
Epoch 4/30. Loss: 0.7204: 100%|██████████| 391/391 [00:09<00:00, 39.20it/s]
[2025-04-09 18:00:06] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 86.02it/s]
Accuracy of the network on test images: 69.88 %
[2025-04-09 18:00:07] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:00:07] [INFO] [trainer:train:119] Learning rate: 0.00654508497187397
Epoch 5/30. Loss: 0.7111: 100%|██████████| 391/391 [00:09<00:00, 39.68it/s]
[2025-04-09 18:00:17] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.22it/s]
[2025-04-09 18:00:18] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:00:18] [INFO] [trainer:train:119] Learning rate: 0.005000000000002133
Epoch 6/30. Loss: 0.7111203670501709:   0%|          | 0/391 [00:00<?, ?it/s]Accuracy of the network on test images: 70.39 %
Epoch 6/30. Loss: 0.8476: 100%|██████████| 391/391 [00:09<00:00, 39.74it/s]
[2025-04-09 18:00:28] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 86.75it/s]
Accuracy of the network on test images: 70.16 %
[2025-04-09 18:00:29] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:00:29] [INFO] [trainer:train:119] Learning rate: 0.0034549150281256882
Epoch 7/30. Loss: 0.7682: 100%|██████████| 391/391 [00:09<00:00, 39.11it/s]
[2025-04-09 18:00:39] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.41it/s]
Accuracy of the network on test images: 70.08 %
[2025-04-09 18:00:40] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:00:40] [INFO] [trainer:train:119] Learning rate: 0.007938926261462524
Epoch 8/30. Loss: 0.6903: 100%|██████████| 391/391 [00:09<00:00, 39.71it/s]
[2025-04-09 18:00:50] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.50it/s]
Accuracy of the network on test images: 69.89 %
[2025-04-09 18:00:50] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:00:50] [INFO] [trainer:train:119] Learning rate: 0.0009549150281258284
Epoch 9/30. Loss: 0.6907: 100%|██████████| 391/391 [00:09<00:00, 40.16it/s]
[2025-04-09 18:01:00] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.29it/s]
Accuracy of the network on test images: 70.14 %
[2025-04-09 18:01:01] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:01:01] [INFO] [trainer:train:119] Learning rate: 0.009755282581478661
Epoch 10/30. Loss: 0.6466: 100%|██████████| 391/391 [00:09<00:00, 39.39it/s]
[2025-04-09 18:01:11] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 86.31it/s]
Accuracy of the network on test images: 70.12 %
[2025-04-09 18:01:12] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:01:12] [INFO] [trainer:train:119] Learning rate: 0.0
Epoch 11/30. Loss: 0.8138: 100%|██████████| 391/391 [00:10<00:00, 39.02it/s]
[2025-04-09 18:01:22] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.78it/s]
[2025-04-09 18:01:23] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:01:23] [INFO] [trainer:train:119] Learning rate: 0.009755282581474463
Epoch 12/30. Loss: 0.8138304948806763:   0%|          | 0/391 [00:00<?, ?it/s]Accuracy of the network on test images: 70.39 %
Epoch 12/30. Loss: 0.7297: 100%|██████████| 391/391 [00:10<00:00, 39.00it/s]
[2025-04-09 18:01:33] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 86.26it/s]
[2025-04-09 18:01:34] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:01:34] [INFO] [trainer:train:119] Learning rate: 0.0009549150281250817
Epoch 13/30. Loss: 0.7296999096870422:   0%|          | 0/391 [00:00<?, ?it/s]Accuracy of the network on test images: 70.22 %
Epoch 13/30. Loss: 0.8079: 100%|██████████| 391/391 [00:09<00:00, 39.32it/s]
[2025-04-09 18:01:44] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.01it/s]
Accuracy of the network on test images: 69.85 %
[2025-04-09 18:01:45] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:01:45] [INFO] [trainer:train:119] Learning rate: 0.007938926261469364
Epoch 14/30. Loss: 0.6428: 100%|██████████| 391/391 [00:10<00:00, 38.40it/s]
[2025-04-09 18:01:55] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 86.52it/s]
[2025-04-09 18:01:56] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:01:56] [INFO] [trainer:train:119] Learning rate: 0.0034549150281231126
Epoch 15/30. Loss: 0.6427880525588989:   0%|          | 0/391 [00:00<?, ?it/s]Accuracy of the network on test images: 70.58 %
Epoch 15/30. Loss: 0.6621: 100%|██████████| 391/391 [00:09<00:00, 39.46it/s]
[2025-04-09 18:02:06] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.61it/s]
Accuracy of the network on test images: 70.07 %
[2025-04-09 18:02:07] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:02:07] [INFO] [trainer:train:119] Learning rate: 0.005000000000002163
Epoch 16/30. Loss: 0.5832: 100%|██████████| 391/391 [00:09<00:00, 39.84it/s]
[2025-04-09 18:02:16] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.84it/s]
[2025-04-09 18:02:17] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:02:17] [INFO] [trainer:train:119] Learning rate: 0.0065450849718760185
Epoch 17/30. Loss: 0.5831700563430786:   0%|          | 0/391 [00:00<?, ?it/s]Accuracy of the network on test images: 70.54 %
Epoch 17/30. Loss: 0.7889: 100%|██████████| 391/391 [00:09<00:00, 39.45it/s]
[2025-04-09 18:02:27] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.42it/s]
Accuracy of the network on test images: 70.47 %
[2025-04-09 18:02:28] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:02:28] [INFO] [trainer:train:119] Learning rate: 0.0020610737385384032
Epoch 18/30. Loss: 0.6795: 100%|██████████| 391/391 [00:09<00:00, 39.35it/s]
[2025-04-09 18:02:38] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 86.96it/s]
[2025-04-09 18:02:39] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:02:39] [INFO] [trainer:train:119] Learning rate: 0.009045084971873769
Epoch 19/30. Loss: 0.6794585585594177:   0%|          | 0/391 [00:00<?, ?it/s]Accuracy of the network on test images: 69.99 %
Epoch 19/30. Loss: 0.7084: 100%|██████████| 391/391 [00:09<00:00, 39.79it/s]
[2025-04-09 18:02:49] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.17it/s]
Accuracy of the network on test images: 70.03 %
[2025-04-09 18:02:50] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:02:50] [INFO] [trainer:train:119] Learning rate: 0.00024471741852435946
Epoch 20/30. Loss: 0.6325: 100%|██████████| 391/391 [00:09<00:00, 39.61it/s]
[2025-04-09 18:02:59] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.24it/s]
Accuracy of the network on test images: 69.73 %
[2025-04-09 18:03:00] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:03:00] [INFO] [trainer:train:119] Learning rate: 0.010000000000008395
Epoch 21/30. Loss: 0.8535: 100%|██████████| 391/391 [00:09<00:00, 40.23it/s]
[2025-04-09 18:03:10] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.08it/s]
Accuracy of the network on test images: 70.41 %
[2025-04-09 18:03:11] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:03:11] [INFO] [trainer:train:119] Learning rate: 0.00024471741852423234
Epoch 22/30. Loss: 0.8908: 100%|██████████| 391/391 [00:09<00:00, 39.22it/s]
[2025-04-09 18:03:21] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.96it/s]
Accuracy of the network on test images: 70.17 %
[2025-04-09 18:03:22] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:03:22] [INFO] [trainer:train:119] Learning rate: 0.009045084971891987
Epoch 23/30. Loss: 0.5888: 100%|██████████| 391/391 [00:09<00:00, 39.78it/s]
[2025-04-09 18:03:32] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 86.49it/s]
Accuracy of the network on test images: 70.43 %
[2025-04-09 18:03:33] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:03:33] [INFO] [trainer:train:119] Learning rate: 0.0020610737385417808
Epoch 24/30. Loss: 0.8009: 100%|██████████| 391/391 [00:09<00:00, 40.02it/s]
[2025-04-09 18:03:42] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.37it/s]
[2025-04-09 18:03:43] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:03:43] [INFO] [trainer:train:119] Learning rate: 0.006545084971893022
Epoch 25/30. Loss: 0.8008933663368225:   0%|          | 0/391 [00:00<?, ?it/s]Accuracy of the network on test images: 69.42 %
Epoch 25/30. Loss: 0.5872: 100%|██████████| 391/391 [00:09<00:00, 39.39it/s]
[2025-04-09 18:03:53] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 86.46it/s]
Accuracy of the network on test images: 70.40 %
[2025-04-09 18:03:54] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:03:54] [INFO] [trainer:train:119] Learning rate: 0.004999999999999017
Epoch 26/30. Loss: 0.7181: 100%|██████████| 391/391 [00:09<00:00, 39.28it/s]
[2025-04-09 18:04:04] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.46it/s]
Accuracy of the network on test images: 70.34 %
[2025-04-09 18:04:05] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:04:05] [INFO] [trainer:train:119] Learning rate: 0.0034549150281291746
Epoch 27/30. Loss: 0.5566: 100%|██████████| 391/391 [00:09<00:00, 39.43it/s]
[2025-04-09 18:04:15] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.26it/s]
[2025-04-09 18:04:16] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:04:16] [INFO] [trainer:train:119] Learning rate: 0.007938926261468107
Epoch 28/30. Loss: 0.5565961003303528:   0%|          | 0/391 [00:00<?, ?it/s]Accuracy of the network on test images: 70.36 %
Epoch 28/30. Loss: 0.8134: 100%|██████████| 391/391 [00:09<00:00, 40.02it/s]
[2025-04-09 18:04:26] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 88.11it/s]
Accuracy of the network on test images: 70.14 %
[2025-04-09 18:04:26] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:04:26] [INFO] [trainer:train:119] Learning rate: 0.0009549150281239499
Epoch 29/30. Loss: 0.7255: 100%|██████████| 391/391 [00:09<00:00, 39.73it/s]
[2025-04-09 18:04:36] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.08it/s]
Accuracy of the network on test images: 70.47 %
[2025-04-09 18:04:37] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:04:37] [INFO] [trainer:train:119] Learning rate: 0.00975528258146501
Epoch 30/30. Loss: 0.6924: 100%|██████████| 391/391 [00:09<00:00, 39.11it/s]
[2025-04-09 18:04:47] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 86.19it/s]
Accuracy of the network on test images: 70.24 %
[2025-04-09 18:04:48] [INFO] [trainer:train:148] Reentering training mode...
[2025-04-09 18:04:48] [INFO] [trainer:eval:58] Entering evaluation mode...
Validation: 100%|██████████| 79/79 [00:00<00:00, 87.49it/s]
Accuracy of the network on test images: 70.24 %
"""

# If using the file, replace log_lines assignment:
# log_lines = log_text.splitlines()
log_lines = log_text.splitlines()

# We'll create a dictionary mapping epoch number to the recorded learning rate.
epoch_lr = {}
current_lr = None

# Regular expressions to capture learning rate lines and epoch lines.
lr_regex = re.compile(r"Learning rate:\s*([\d\.eE+-]+)")
epoch_regex = re.compile(r"Epoch\s+(\d+)/")

# Loop over each line from the log
for line in log_lines:
    # Check for a learning rate entry
    lr_match = lr_regex.search(line)
    if lr_match:
        current_lr = float(lr_match.group(1))
    # Check for an epoch entry
    epoch_match = epoch_regex.search(line)
    if epoch_match and current_lr is not None:
        epoch = int(epoch_match.group(1))
        # Record the learning rate for this epoch.
        # If multiple lines mention the same epoch, the final reading is used.
        epoch_lr[epoch] = current_lr

# Sort the epochs and retrieve learning rates in order.
epochs = sorted(epoch_lr.keys())
lrs = [epoch_lr[ep] for ep in epochs]

# Plot the learning rate over epochs.
plt.figure(figsize=(8, 4))
plt.plot(epochs, lrs, marker='o', linestyle='-', color='b')
plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.title("Learning Rate vs. Epochs")
plt.grid(True)
plt.show()
