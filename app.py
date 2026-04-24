from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import os
import json
from datetime import datetime
import tempfile
from werkzeug.utils import secure_filename

# Palette warna yang sama untuk Backend dan Frontend
CLUSTER_COLORS = ['#c5a059', '#6366f1', '#10b981', '#f43f5e', '#8b5cf6', '#06b6d4', '#f59e0b', '#ec4899', '#3b82f6', '#14b8a6']

app = Flask(__name__)
CORS(app)

# Konfigurasi
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
DATA_FOLDER = os.path.join(os.path.dirname(__file__), 'data')

# Logika Hybrid Path untuk Vercel
if os.environ.get('VERCEL'):
    UPLOAD_FOLDER = '/tmp'
else:
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')

os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load dataset default
DATA_PATH = os.path.join(DATA_FOLDER, 'Klasifikasi Tingkat Kemiskinan di Indonesia.csv')
CUSTOM_DATA_PATH = None

def load_data():
    """Load dan preprocess data"""
    try:
        path_to_load = CUSTOM_DATA_PATH if CUSTOM_DATA_PATH else DATA_PATH
        df = pd.read_csv(path_to_load)
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def preprocess_data(df):
    """Preprocessing data untuk clustering"""
    df_clean = df.copy()
    
    # Pilih kolom yang relevan untuk clustering (semua fitur numerik)
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    
    # Kecualikan kolom ID atau Unnamed jika ada
    features = [col for col in numeric_cols if not col.lower().startswith('unnamed') and not col.lower().endswith('id')]
    
    if not features:
        return df_clean, []
    
    # Isi nilai yang kosong (NaN) dengan nilai rata-rata kolom
    # Ini mencegah semua baris terhapus jika ada sedikit data kosong
    df_clean[features] = df_clean[features].fillna(df_clean[features].mean())
    
    # Hapus kolom yang seluruh isinya kosong (jika ada)
    df_clean = df_clean.dropna(axis=1, how='all')
    
    # Pastikan fitur yang dicek hanya yang masih ada di dataframe
    features = [f for f in features if f in df_clean.columns]
    
    # Jika masih ada baris bermasalah, hapus baris tersebut
    df_clean = df_clean.dropna(subset=features)
    
    return df_clean, features

def calculate_optimal_k(X_scaled, max_k=10):
    """Hitung K optimal menggunakan Elbow Method dan Silhouette Score"""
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
    """Plot Elbow Method"""
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Jumlah Cluster (K)', fontsize=12, fontweight='bold')
    plt.ylabel('Inertia (Within-cluster sum of squares)', fontsize=12, fontweight='bold')
    plt.title('Metode Elbow untuk Menentukan K Optimal', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Convert ke base64
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def plot_silhouette_method(k_range, silhouette_scores):
    """Plot Silhouette Score"""
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
    plt.xlabel('Jumlah Cluster (K)', fontsize=12, fontweight='bold')
    plt.ylabel('Silhouette Score', fontsize=12, fontweight='bold')
    plt.title('Silhouette Score untuk Menentukan K Optimal', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=max(silhouette_scores), color='r', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    # Convert ke base64
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def plot_clustering_result(df_clean, X_scaled, labels, k, features):
    """Plot hasil clustering menggunakan 2 fitur teratas dengan Legenda Diskrit"""
    plt.figure(figsize=(12, 8))
    
    # Plot setiap cluster secara terpisah dengan warna dari palette kustom
    for i in range(k):
        mask = (labels == i)
        color = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
        plt.scatter(X_scaled[mask, 0], X_scaled[mask, 1], 
                    label=f'Cluster {i}',
                    color=color,
                    s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    plt.xlabel(features[0][:40], fontsize=11, fontweight='bold')
    plt.ylabel(features[1][:40], fontsize=11, fontweight='bold')
    plt.title(f'Hasil Clustering Tingkat Kemiskinan (K={k})', 
             fontsize=14, fontweight='bold')
    
    # Tambahkan legenda diskrit (bukan colorbar)
    plt.legend(title="Daftar Cluster", loc='best', frameon=True)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Convert ke base64
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def plot_cluster_distribution(labels, k):
    """Plot distribusi jumlah data per cluster"""
    unique, counts = np.unique(labels, return_counts=True)
    
    plt.figure(figsize=(10, 6))
    # Gunakan palette warna yang sama
    colors = [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in unique]
    bars = plt.bar(unique, counts, color=colors, edgecolor='black', linewidth=1.5)
    
    plt.xlabel('Cluster', fontsize=12, fontweight='bold')
    plt.ylabel('Jumlah Wilayah', fontsize=12, fontweight='bold')
    plt.title(f'Distribusi Data per Cluster (K={k})', fontsize=14, fontweight='bold')
    plt.xticks(unique)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Tambah label di atas bar
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # Convert ke base64
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return plot_url

def get_cluster_characteristics(df_clean, labels, k, features):
    """Dapatkan karakteristik setiap cluster dan data untuk radar chart"""
    df_clustered = df_clean.copy()
    df_clustered['Cluster'] = labels
    
    # Dapatkan identifier / label item jika ada
    cat_cols = df_clustered.select_dtypes(include=['object']).columns.tolist()
    id_col = cat_cols[0] if len(cat_cols) > 0 else df_clustered.columns[0]
    
    # Normalisasi data untuk Radar Chart (0-1) agar bisa dibandingkan dengan adil
    scaler = MinMaxScaler()
    X_normalized = scaler.fit_transform(df_clean[features])
    df_norm = pd.DataFrame(X_normalized, columns=features)
    df_norm['Cluster'] = labels
    
    characteristics = {}
    radar_data = {
        'labels': [f[:25] + '..' if len(f) > 25 else f for f in features],
        'datasets': []
    }
    
    for cluster_id in range(k):
        cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
        cluster_norm = df_norm[df_norm['Cluster'] == cluster_id]
        
        # Summary characteristics (3 fitur pertama untuk tampilan widget)
        char_data = {
            'Jumlah Item': len(cluster_data),
            'Sample': cluster_data[id_col].astype(str).tolist()[:5]
        }
        
        for f in features[:3]:
            nama_fitur = f[:25] + '...' if len(f) > 25 else f
            char_data[nama_fitur] = float(cluster_data[f].mean().round(2))
            
        characteristics[f'Cluster {cluster_id}'] = char_data
        
        # Radar data (Rata-rata fitur yang sudah dinormalisasi)
        radar_values = cluster_norm[features].mean().fillna(0).tolist()
        radar_data['datasets'].append({
            'label': f'Cluster {cluster_id}',
            'data': [round(v, 3) for v in radar_values]
        })
    
    return characteristics, radar_data

@app.route('/')
def index():
    """Halaman utama"""
    return render_template('index.html')

@app.route('/api/info')
def api_info():
    """API untuk info aplikasi"""
    df = load_data()
    if df is None:
        return jsonify({'error': 'Data tidak ditemukan'}), 404
    
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    info = {
        'total_rows': len(df),
        'total_kategori': df[cat_cols[0]].nunique() if cat_cols else 0,
        'fitur_clustering': len(num_cols),
        'is_custom': CUSTOM_DATA_PATH is not None,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    return jsonify(info)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    """API untuk analisis clustering"""
    try:
        data = request.json
        k = int(data.get('k', 3))
        
        if k < 2 or k > 10:
            return jsonify({'error': 'K harus antara 2 dan 10'}), 400
        
        # Load dan preprocess data
        df = load_data()
        if df is None:
            return jsonify({'error': 'Data tidak ditemukan'}), 404
        
        df_clean, features = preprocess_data(df)
        
        if len(df_clean) == 0:
            return jsonify({'error': 'Data tidak valid setelah preprocessing'}), 400
        
        # Prepare data
        X = df_clean[features]
        
        # Normalisasi
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Jalankan K-Means
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        # Hitung silhouette score
        sil_score = float(silhouette_score(X_scaled, labels))
        
        # Generate plots
        clustering_plot = plot_clustering_result(df_clean, X_scaled, labels, k, features)
        distribution_plot = plot_cluster_distribution(labels, k)
        
        # Get characteristics and radar data
        characteristics, radar_data = get_cluster_characteristics(df_clean, labels, k, features)
        
        # Tambah cluster ke dataframe
        df_clean['Cluster'] = labels
        
        # Prepare tabular response (Get identifying columns)
        cat_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
        id_col1 = cat_cols[0] if len(cat_cols) > 0 else features[0]
        id_col2 = cat_cols[1] if len(cat_cols) > 1 else (features[1] if len(features) > 1 else id_col1)
        
        hasil_detail = []
        for _, row in df_clean.iterrows():
            hasil_detail.append({
                'Col1': str(row[id_col1]),
                'Col2': str(row[id_col2]),
                'Cluster': int(row['Cluster'])
            })
            
        # Prepare response
        response = {
            'success': True,
            'k': k,
            'silhouette_score': sil_score,
            'clustering_plot': f'data:image/png;base64,{clustering_plot}',
            'distribution_plot': f'data:image/png;base64,{distribution_plot}',
            'characteristics': characteristics,
            'radar_data': radar_data,
            'total_rows': len(df_clean),
            'hasil_detail': hasil_detail,
            'headers': [id_col1, id_col2, 'Cluster']
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/optimal-k', methods=['GET'])
def optimal_k():
    """API untuk menemukan K optimal"""
    try:
        df = load_data()
        if df is None:
            return jsonify({'error': 'Data tidak ditemukan'}), 404
        
        df_clean, features = preprocess_data(df)
        
        if len(df_clean) == 0:
            return jsonify({'error': 'Data tidak valid setelah preprocessing'}), 400
            
        X = df_clean[features]
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Hitung untuk K 2-10
        k_range, inertias, silhouette_scores = calculate_optimal_k(X_scaled, max_k=10)
        
        # Generate plots
        elbow_plot = plot_elbow_method(k_range, inertias)
        silhouette_plot = plot_silhouette_method(k_range, silhouette_scores)
        
        # Temukan K optimal (highest silhouette score)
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

@app.route('/about')
def about():
    """Halaman tentang"""
    return render_template('about.html')

@app.route('/api/upload', methods=['POST'])
def upload_dataset():
    """Upload dataset kustom"""
    global CUSTOM_DATA_PATH
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diunggah'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'File kosong'}), 400
        
    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'File harus berformat CSV'}), 400
        
    try:
        # Simpan ke folder uploads di dalam project
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        # Tes baca
        df = pd.read_csv(filepath)
        if df.empty:
            return jsonify({'error': 'Dataset kosong'}), 400
            
        CUSTOM_DATA_PATH = filepath
        return jsonify({
            'success': True, 
            'message': 'Dataset berhasil diunggah',
            'rows': len(df)
        })
    except Exception as e:
        return jsonify({'error': f'Gagal membaca file: {str(e)}'}), 500

@app.route('/api/reset', methods=['POST'])
def reset_dataset():
    """Kembali ke dataset bawaan"""
    global CUSTOM_DATA_PATH
    CUSTOM_DATA_PATH = None
    return jsonify({'success': True, 'message': 'Dataset direset ke bawaan'})

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'}), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)