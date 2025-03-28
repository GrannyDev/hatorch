import matplotlib.pyplot as plt
import csv

# Read data from CSV file
file_path = "../log.csv"

# Initialize lists
epochs = []
loss = []
accuracy = []

# Open and read CSV file
with open(file_path, 'r') as file:
    reader = csv.reader(file)
    next(reader)  # Skip header
    for row in reader:
        epochs.append(int(row[0]))
        loss.append(float(row[1]))
        accuracy.append(float(row[2]))

# Create figure and axis
fig, ax1 = plt.subplots()

# Plot Loss
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss', color='tab:red')
ax1.plot(epochs, loss, 'r-o', label='Loss')
ax1.tick_params(axis='y', labelcolor='tab:red')

# Create second axis for Accuracy
ax2 = ax1.twinx()
ax2.set_ylabel('Accuracy (%)', color='tab:blue')
ax2.plot(epochs, accuracy, 'b-s', label='Accuracy')
ax2.tick_params(axis='y', labelcolor='tab:blue')

# Title and layout
plt.title('Loss and Accuracy over Epochs')
fig.tight_layout()
plt.show()