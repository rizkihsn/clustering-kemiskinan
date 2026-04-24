from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import os
from datetime import datetime

app = Flask(__name__, 
           static_folder=os.path.join(os.path.dirname(__file__), '../static'),
           template_folder=os.path.join(os.path.dirname(__file__), '../templates'))

CORS(app)

# Konfigurasi
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Path ke data
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, 'data')
DATA_PATH = os.path.join(DATA_FOLDER, 'Klasifikasi_Tingkat_Kemiskinan_di_Indonesia.csv')

# ============================================
# FUNGSI UTAMA
# ============================================

def load_data():
    """Load data dari CSV"""
    try:
        if os.path.exists(DATA_PATH):
            df = pd.read_csv(DATA_PATH)
            return df
        return None
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def preprocess_data(df):
    """Preprocess data"""
    features = [
        'Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)',
        'Rata-rata Lama Sekolah Penduduk 15+ (Tahun)',
        'Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)',
        'Indeks Pembangunan Manusia',
        'Umur Harapan Hidup (Tahun)',
        'Persentase rumah tangga yang memiliki akses terhadap sanitasi layak',
        'Persentase rumah tangga yang memiliki akses terhadap air minum layak',
        'Tingkat Pengangguran Terbuka',
        'Tingkat Partisipasi Angkatan Kerja'
    ]
    
    df_clean = df.copy()
    
    for col in features:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()
    
    for col in features:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
    df_clean = df_clean.dropna(subset=features)
    
    return df_clean, features

def calculate_optimal_k(X_scaled, max_k=10):
    """Calculate optimal K"""
    inertias = []
    silhouette_scores = []
    k_range = range(2, max_k + 1)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))
    
    return list(k_range), inertias, silhouette_scores

def plot_elbow_method(k_range, inertias):
    """Plot elbow method"""
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Jumlah Cluster (K)', fontsize=12, fontweight='bold')
    plt.ylabel('Inertia', fontsize=12, fontweight='bold')
    plt.title('Metode Elbow', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def plot_silhouette_method(k_range, silhouette_scores):
    """Plot silhouette"""
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
    plt.xlabel('Jumlah Cluster (K)', fontsize=12, fontweight='bold')
    plt.ylabel('Silhouette Score', fontsize=12, fontweight='bold')
    plt.title('Silhouette Score', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def plot_clustering_result(df_clean, X_scaled, labels, k, features):
    """Plot clustering result"""
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(X_scaled[:, 0], X_scaled[:, 1], 
                         c=labels, cmap='viridis', 
                         s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    plt.xlabel(features[0][:40], fontsize=11, fontweight='bold')
    plt.ylabel(features[1][:40], fontsize=11, fontweight='bold')
    plt.title(f'Hasil Clustering (K={k})', fontsize=14, fontweight='bold')
    plt.colorbar(scatter, label='Cluster')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def plot_cluster_distribution(labels, k):
    """Plot distribution"""
    unique, counts = np.unique(labels, return_counts=True)
    
    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique)))
    bars = plt.bar(unique, counts, color=colors, edgecolor='black', linewidth=1.5)
    
    plt.xlabel('Cluster', fontsize=12, fontweight='bold')
    plt.ylabel('Jumlah Wilayah', fontsize=12, fontweight='bold')
    plt.title(f'Distribusi Data (K={k})', fontsize=14, fontweight='bold')
    plt.xticks(unique)
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def get_cluster_characteristics(df_clean, labels, k, features):
    """Get cluster characteristics"""
    df_clustered = df_clean.copy()
    df_clustered['Cluster'] = labels
    
    characteristics = {}
    for cluster_id in range(k):
        cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
        
        characteristics[f'Cluster {cluster_id}'] = {
            'Jumlah Wilayah': len(cluster_data),
            'Rata-rata Kemiskinan': float(cluster_data['Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)'].mean().round(2)),
            'Rata-rata IPM': float(cluster_data['Indeks Pembangunan Manusia'].mean().round(2)),
            'Rata-rata Pengangguran': float(cluster_data['Tingkat Pengangguran Terbuka'].mean().round(2)),
            'Wilayah': cluster_data['Kab/Kota'].tolist()[:5]
        }
    
    return characteristics

# ============================================
# ROUTES
# ============================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/api/info')
def api_info():
    df = load_data()
    if df is None:
        return jsonify({'error': 'Data tidak ditemukan'}), 404
    
    info = {
        'total_wilayah': len(df),
        'total_provinsi': df['Provinsi'].nunique(),
        'fitur_clustering': 9,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    return jsonify(info)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json
        k = int(data.get('k', 3))
        
        if k < 2 or k > 10:
            return jsonify({'error': 'K harus antara 2 dan 10'}), 400
        
        df = load_data()
        if df is None:
            return jsonify({'error': 'Data tidak ditemukan'}), 404
        
        df_clean, features = preprocess_data(df)
        
        if len(df_clean) == 0:
            return jsonify({'error': 'Data tidak valid'}), 400
        
        X = df_clean[features]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        sil_score = float(silhouette_score(X_scaled, labels))
        
        clustering_plot = plot_clustering_result(df_clean, X_scaled, labels, k, features)
        distribution_plot = plot_cluster_distribution(labels, k)
        
        characteristics = get_cluster_characteristics(df_clean, labels, k, features)
        
        df_clean['Cluster'] = labels
        
        response = {
            'success': True,
            'k': k,
            'silhouette_score': sil_score,
            'clustering_plot': f'data:image/png;base64,{clustering_plot}',
            'distribution_plot': f'data:image/png;base64,{distribution_plot}',
            'characteristics': characteristics,
            'total_wilayah': len(df_clean),
            'hasil_detail': df_clean[['Provinsi', 'Kab/Kota', 'Cluster']].to_dict('records')
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/optimal-k', methods=['GET'])
def optimal_k():
    try:
        df = load_data()
        if df is None:
            return jsonify({'error': 'Data tidak ditemukan'}), 404
        
        df_clean, features = preprocess_data(df)
        X = df_clean[features]
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        k_range, inertias, silhouette_scores = calculate_optimal_k(X_scaled, max_k=10)
        
        elbow_plot = plot_elbow_method(k_range, inertias)
        silhouette_plot = plot_silhouette_method(k_range, silhouette_scores)
        
        optimal_k_value = k_range[silhouette_scores.index(max(silhouette_scores))]
        
        response = {
            'success': True,
            'optimal_k': optimal_k_value,
            'elbow_plot': f'data:image/png;base64,{elbow_plot}',
            'silhouette_plot': f'data:image/png;base64,{silhouette_plot}',
            'k_range': k_range,
            'inertias': inertias,
            'silhouette_scores': silhouette_scores
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy'}), 200

# Export untuk Vercel
from wsgiref.simple_server import make_server

if __name__ == '__main__':
    app.run(debug=False)