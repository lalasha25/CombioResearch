import pandas as pd
import numpy as np
import os
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from imblearn.over_sampling import SMOTE 

WINDOW_SIZE = 50 
TARGET_GENES = ['KCNJ11', 'ZNF644', 'IL33']
FASTA_FILES = {'1': 'chr1.fa', '9': 'chr9.fa', '11': 'chr11.fa'}

def one_hot_encode(seq):
    mapping = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1]}
    return np.array([mapping.get(char, [0,0,0,0]) for char in seq.upper()])

def assign_label(row):
    if 'Benign' in str(row['ClinicalSignificance']): return 0
    elif row['GeneSymbol'] == 'KCNJ11': return 1
    elif row['GeneSymbol'] == 'ZNF644': return 2
    elif row['GeneSymbol'] == 'IL33': return 3
    return 0


print(" [1/4] Membaca database ClinVar...")
kolom_penting = ['Assembly', 'Chromosome', 'PositionVCF', 'GeneSymbol', 'ClinicalSignificance']
df = pd.read_csv('variant_summary.txt', sep='\t', low_memory=False, usecols=kolom_penting)
df = df[(df['Assembly'] == 'GRCh38') & (df['GeneSymbol'].isin(TARGET_GENES))]
df = df[df['ClinicalSignificance'].str.contains('Pathogenic|Benign', case=False, na=False)]
df['TargetLabel'] = df.apply(assign_label, axis=1)

print("[2/4] Memuat DNA Kromosom...")
chromosomes = {}
for chr_num, file_name in FASTA_FILES.items():
    if os.path.exists(file_name):
        chromosomes[chr_num] = SeqIO.read(file_name, "fasta").seq

print("\n[3/4] Mengekstrak urutan DNA...")
X_raw, y_raw = [], []
for index, row in tqdm(df.iterrows(), total=df.shape[0]):
    chr_num = str(row['Chromosome'])
    if chr_num not in chromosomes: continue
    pos = int(row['PositionVCF']) - 1
    seq = chromosomes[chr_num]
    start, end = pos - WINDOW_SIZE, pos + WINDOW_SIZE + 1
    if start >= 0 and end <= len(seq):
        snippet = str(seq[start:end])
        if len(snippet) == (WINDOW_SIZE * 2 + 1):
            X_raw.append(one_hot_encode(snippet))
            y_raw.append(row['TargetLabel'])

X_raw = np.array(X_raw)
y_raw = np.array(y_raw)

print("\n Memulai proses SMOTE (Augmentasi Data Sintetis)...")
n_samples, n_steps, n_features = X_raw.shape
X_flat = X_raw.reshape(n_samples, n_steps * n_features)


smote = SMOTE(sampling_strategy='auto', k_neighbors=min(2, np.min(np.bincount(y_raw))-1), random_state=42)
X_resampled_flat, y_resampled = smote.fit_resample(X_flat, y_raw)

X_resampled = X_resampled_flat.reshape(-1, n_steps, n_features)
y_resampled_cat = to_categorical(y_resampled, num_classes=4)

print(f"   Data berhasil diseimbangkan!")
print(f"   Sebelum SMOTE: {np.bincount(y_raw)}")
print(f"   Setelah SMOTE: {np.bincount(y_resampled)}")

X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled_cat, test_size=0.2, random_state=42)

print("\n Memulai Training 1D-CNN dengan Dataset Seimbang...")
model = Sequential([
    Conv1D(64, 10, activation='relu', input_shape=(n_steps, n_features)),
    MaxPooling1D(2),
    Dropout(0.2),
    Conv1D(128, 5, activation='relu'),
    MaxPooling1D(2),
    Dropout(0.2),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(4, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=1)

y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)
target_names = ['Normal (0)', 'Diabetes (1)', 'Miopia (2)', 'Asma (3)']

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))

plt.figure(figsize=(10, 7))
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Greens', xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix - Setelah Implementasi SMOTE')
plt.show()

acc_percent = accuracy_score(y_true, y_pred) * 100
precision, recall, fscore, support = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)

print("\n==========================================")
print(" RINGKASAN PERSENTASE KEBERHASILAN AI")
print("==========================================")
print(f" Akurasi Total (Keberhasilan Global) : {acc_percent:.2f}%")
print(f" Rata-rata Presisi (Ketepatan Tebakan): {precision * 100:.2f}%")
print(f" Rata-rata Recall (Daya Tangkap Model): {recall * 100:.2f}%")
print(f" Rata-rata F1-Score (Performa Final)  : {fscore * 100:.2f}%")
print("==========================================\n")