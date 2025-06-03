import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from tqdm import tqdm  # Barra de progreso
import shutil

# Configuración
folder = 'frames_aleatorios/'
n_clusters = 5
n_samples = 5

def move_frames_to_clusters(image_paths, labels, base_output='frames_por_cluster'):
    print("Moviendo frames a carpetas por clúster...")
    os.makedirs(base_output, exist_ok=True)
    for path, label in tqdm(zip(image_paths, labels), total=len(labels), desc="Moviendo archivos"):
        cluster_dir = os.path.join(base_output, f'cluster_{label}')
        os.makedirs(cluster_dir, exist_ok=True)
        filename = os.path.basename(path)
        dest_path = os.path.join(cluster_dir, filename)
        shutil.copy2(path, dest_path)  # Usa copy2 para mantener metadatos
    print(f"Frames organizados en subdirectorios dentro de '{base_output}/'")


# 1. Cargar imágenes y calcular histogramas
def load_histograms(folder):
    print("Cargando imágenes y calculando histogramas...")
    histograms = []
    image_paths = []
    files = sorted([f for f in os.listdir(folder) if f.endswith(('.jpg', '.png'))])
    for filename in tqdm(files, desc="Procesando imágenes"):
        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        img = cv2.resize(img, (224, 224))
        hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8],
                            [0, 256, 0, 256, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        histograms.append(hist)
        image_paths.append(path)
    print(f"Total de imágenes procesadas: {len(image_paths)}")
    return np.array(histograms), image_paths

# 2. Reducir dimensionalidad
def reduce_dimensions(data, n_components=20):
    print("Aplicando PCA para reducir dimensionalidad...")
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(data)
    print(f"Dimensiones reducidas a {n_components}")
    return reduced

# 3. Agrupar con KMeans
def cluster_data(data, n_clusters):
    print(f"Agrupando en {n_clusters} clústeres con KMeans...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(data)
    print("Clustering completado.")
    return labels

# 4. Visualizar ejemplos de cada clúster
def visualize_clusters(image_paths, labels, n_samples=5):
    print("Visualizando ejemplos de cada clúster...")
    unique_labels = np.unique(labels)
    for label in tqdm(unique_labels, desc="Mostrando clústeres"):
        indices = np.where(labels == label)[0]
        sample_indices = np.random.choice(indices, min(n_samples, len(indices)), replace=False)
        plt.figure(figsize=(15, 3))
        for i, idx in enumerate(sample_indices):
            img = cv2.imread(image_paths[idx])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.subplot(1, n_samples, i + 1)
            plt.imshow(img)
            plt.axis('off')
        plt.suptitle(f'Cluster {label}')
        plt.show()
    print("Visualización completada.")



# Ejecutar pipeline
print("Iniciando análisis de frames...")
histograms, image_paths = load_histograms(folder)
reduced = reduce_dimensions(histograms)
labels = cluster_data(reduced, n_clusters=n_clusters)
visualize_clusters(image_paths, labels, n_samples=n_samples)
move_frames_to_clusters(image_paths, labels)
print("Proceso finalizado.")

