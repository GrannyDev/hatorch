import matplotlib.pyplot as plt
import csv

# Read data from CSV file
file_path = "log_int4_cosine_90.csv"

# Initialize lists
epochs = []
training_loss = []
valid_loss = []
accuracy = []

# Open and read CSV file
with open(file_path, 'r') as file:
    reader = csv.reader(file)
    next(reader)  # Skip header
    for row in reader:
        epochs.append(int(row[0]))
        training_loss.append(float(row[1]))
        valid_loss.append(float(row[2]))
        accuracy.append(float(row[3]))

# Create figure and axis
fig, ax1 = plt.subplots()

# Plot Training and Validation Loss
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss', color='tab:blue')
ax1.plot(epochs, training_loss, 'b-o', label='Training Loss')
ax1.plot(epochs, valid_loss, 'm--s', label='Validation Loss')
ax1.tick_params(axis='y', labelcolor='tab:blue')
ax1.legend(loc='upper left')

# Create second axis for Accuracy
ax2 = ax1.twinx()
ax2.set_ylabel('Accuracy (%)', color='tab:green')
ax2.plot(epochs, accuracy, 'g-s', label='Accuracy')
ax2.tick_params(axis='y', labelcolor='tab:green')

# Title and layout
plt.title('Loss and Accuracy over Epochs')
fig.tight_layout()
plt.show()