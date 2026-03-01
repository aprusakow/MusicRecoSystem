import os
import numpy as np
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from scipy.spatial.distance import cdist
import pandas as pd
from adjustText import adjust_text
from sklearn.preprocessing import StandardScaler

# ============================================================================
# KONFIGURACJA
# ============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATABASE_URL = f"sqlite:///{BASE_DIR}/instance/music.db"
OUTPUT_DIR = "plots"

ALGORITHMS = {
    'content_based': 'Content-Based Filtering',
    'collaborative': 'Collaborative Filtering',
    'hybrid':        'Hybrid Filtering'
}

ALGO_COLORS = {
    'content_based': '#b5d1ae',
    'collaborative': '#80ae9a',
    'hybrid':        '#568b87'
}

MILESTONES = [5, 15, 30, 50]

AUDIO_FEATURES = [
    'popularity', 'explicit', 'danceability', 'energy', 'key', 'loudness',
    'mode', 'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo'
]

plt.rcParams.update({
    'figure.facecolor':  'white',
    'axes.facecolor':    'white',
    'axes.edgecolor':    '#cccccc',
    'axes.labelcolor':   '#111111',
    'axes.titlecolor':   '#111111',
    'axes.titleweight':  'normal',
    'axes.labelweight':  'normal',
    'text.color':        '#111111',
    'xtick.color':       '#111111',
    'ytick.color':       '#111111',
    'grid.color':        '#e0e0e0',
    'grid.alpha':        0.8,
    'legend.facecolor':  'white',
    'legend.edgecolor':  '#cccccc',
    'legend.framealpha': 0.9,
    'font.family':       'sans-serif',
    'font.size':         11,
    'font.weight':       'normal',
    'axes.titlesize':    12,
    'axes.labelsize':    11,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})


# ============================================================================
# POBIERANIE DANYCH
# ============================================================================

def load_data(db_url: str) -> pd.DataFrame:
    engine = create_engine(db_url)

    metrics_df = pd.read_sql("""
        SELECT m.*, u.preferred_genres
        FROM metrics m
        JOIN user u ON m.user_id = u.id
    """, engine)

    metrics_df['user_type'] = metrics_df['preferred_genres'].apply(
        lambda g: 'single-genre' if len(g.split(',')) == 1 else 'multi-genre'
    )

    return metrics_df


# ============================================================================
# Eksperyment 1
# ============================================================================

def plot_exp1_metrics_per_algorithm(metrics_df: pd.DataFrame, output_dir: str) -> None:
    """Exp 1: Średnie metryki per algorytm względem liczby ocenionych utworów."""
    metric_colors = {
        'precision': '#1a6b8a',
        'map':       '#2e9e6b',
        'ndcg':      '#4ab8c1',
    }
    metric_labels = {
        'precision': 'Precision@10',
        'map':       'MAP@10',
        'ndcg':      'NDCG@10',
    }
    recall_color = '#0d3f5f'

    for algo_key, algo_name in ALGORITHMS.items():
        fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharey=False)
        fig.suptitle(
            f'Eksperyment 1: Metryki w zależności od liczby ocenionych utworów\n{algo_name}',
            fontsize=13, y=0.98
        )

        df_algo = metrics_df[
            (metrics_df['algorithm'] == algo_key) &
            (metrics_df['k'] == 10)
        ]

        ax0 = axes[0]
        for m, color in metric_colors.items():
            means = [
                df_algo[df_algo['tracks_rated'] == ms][m].dropna().mean()
                for ms in MILESTONES
            ]
            ax0.plot(MILESTONES, means, marker='o', linewidth=2,
                     markersize=6, color=color, label=metric_labels[m])
        ax0.set_ylabel('Wartość metryki')
        ax0.set_ylim(0, 1)
        ax0.set_xlabel('Liczba ocenionych utworów')
        ax0.set_xticks(MILESTONES)
        ax0.grid(True, axis='y', linestyle='--')
        ax0.legend(fontsize=9, loc='lower right')

        ax1 = axes[1]
        means = [
            df_algo[df_algo['tracks_rated'] == ms]['recall'].dropna().mean()
            for ms in MILESTONES
        ]
        ax1.plot(MILESTONES, means, marker='o', linewidth=2,
                 markersize=6, color=recall_color, label='Recall@10')
        ax1.set_ylabel('Wartość metryki')
        ax1.set_xlabel('Liczba ocenionych utworów')
        ax1.set_ylim(0, 0.015)
        ax1.set_xticks(MILESTONES)
        ax1.grid(True, axis='y', linestyle='--')
        ax1.legend(fontsize=9, loc='lower right')

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fname = f'e1_metryki_{algo_key}_wykres.pdf'
        plt.savefig(os.path.join(output_dir, fname), bbox_inches='tight', dpi=150)
        plt.close()


def plot_exp1_satisfaction(metrics_df: pd.DataFrame, output_dir: str) -> None:
    """Exp 1: Satysfakcja wg liczby ocenionych utworów."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(
        'Eksperyment 1: Satysfakcja użytkowników w zależności od liczby ocenionych utworów',
        fontsize=13, y=1.01
    )

    for algo_key, algo_name in ALGORITHMS.items():
        df_algo = metrics_df[metrics_df['algorithm'] == algo_key]
        means = [
            df_algo[df_algo['tracks_rated'] == ms]['satisfaction'].dropna().mean()
            for ms in MILESTONES
        ]
        ax.plot(MILESTONES, means, marker='o', linewidth=2.5, markersize=8,
                color=ALGO_COLORS[algo_key], label=algo_name)

    ax.set_xlabel('Liczba ocenionych utworów')
    ax.set_ylabel('Średnia satysfakcja (1-5)')
    ax.set_xticks(MILESTONES)
    ax.set_ylim(1, 5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.grid(True, axis='y', linestyle='--')
    ax.axhline(y=3, color='#aaaaaa', linestyle=':', linewidth=1.2)
    ax.legend(fontsize=9, loc='lower right')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'e1_satysfakcja_wykres.pdf'),
                bbox_inches='tight', dpi=150)
    plt.close()


# ============================================================================
# Eksperyment 2
# ============================================================================

def plot_exp2_metrics_per_algorithm_and_type(metrics_df: pd.DataFrame, output_dir: str) -> None:
    """
    Exp 2: Średnie metryki per algorytm i typ użytkownika (single-genre vs multi-genre) względem liczby ocenionych utworów.
    3 pliki (jeden per algorytm).
    Każdy plik: 2 kolumny (single-genre | multi-genre) x 2 wiersze (Precision/MAP/NDCG | Recall).
    """
    metric_colors = {
        'precision': '#1a6b8a',
        'map':       '#2e9e6b',
        'ndcg':      '#4ab8c1',
    }
    metric_labels = {
        'precision': 'Precision@10',
        'map':       'MAP@10',
        'ndcg':      'NDCG@10',
    }
    recall_color = '#0d3f5f'

    for algo_key, algo_name in ALGORITHMS.items():
        fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharey='row')
        fig.suptitle(
            f'Eksperyment 2: Metryki w zależności od liczby ocenionych utworów\n{algo_name}',
            fontsize=13, y=0.98
        )

        col_configs = [
            ('single-genre', 'Single-genre users'),
            ('multi-genre',  'Multi-genre users'),
        ]

        for col_idx, (user_type, type_label) in enumerate(col_configs):
            df_type = metrics_df[
                (metrics_df['algorithm'] == algo_key) &
                (metrics_df['user_type'] == user_type) &
                (metrics_df['k'] == 10)
            ]

            # Wiersz 0 – Precision, MAP, NDCG
            ax0 = axes[0][col_idx]
            for m, color in metric_colors.items():
                means = [
                    df_type[df_type['tracks_rated'] == ms][m].dropna().mean()
                    for ms in MILESTONES
                ]
                ax0.plot(MILESTONES, means, marker='o', linewidth=2,
                         markersize=6, color=color, label=metric_labels[m])
            ax0.set_title(type_label, pad=10)
            ax0.set_ylim(0, 1)
            ax0.set_xlabel('Liczba ocenionych utworów')
            ax0.set_xticks(MILESTONES)
            ax0.grid(True, axis='y', linestyle='--')
            ax0.legend(fontsize=9, loc='lower right')

            # Wiersz 1 – Recall
            ax1 = axes[1][col_idx]
            means = [
                df_type[df_type['tracks_rated'] == ms]['recall'].dropna().mean()
                for ms in MILESTONES
            ]
            ax1.plot(MILESTONES, means, marker='o', linewidth=2,
                     markersize=6, color=recall_color, label='Recall@10')
            ax1.set_ylim(0, 0.015)
            ax1.set_xlabel('Liczba ocenionych utworów')
            ax1.set_xticks(MILESTONES)
            ax1.grid(True, axis='y', linestyle='--')
            ax1.legend(fontsize=9, loc='lower right')

        axes[0][0].set_ylabel('Wartość metryki')
        axes[1][0].set_ylabel('Wartość metryki')

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fname = f'e2_metryki_{algo_key}_wykres.pdf'
        plt.savefig(os.path.join(output_dir, fname), bbox_inches='tight', dpi=150)
        plt.close()


def plot_exp2_satisfaction(metrics_df: pd.DataFrame, output_dir: str) -> None:
    """Exp 2: Satysfakcja per typ użytkownika."""
    for user_type, type_label, fname in [
        ('single-genre', 'Single-genre users', 'e2_satysfakcja_single_wykres.pdf'),
        ('multi-genre',  'Multi-genre users',  'e2_satysfakcja_multi_wykres.pdf'),
    ]:
        df_type = metrics_df[metrics_df['user_type'] == user_type]

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle(
            f'Eksperyment 2: Satysfakcja użytkowników w zależności od liczby ocenionych utworów\n'
            f'({type_label})',
            fontsize=13, y=1.01
        )

        for algo_key, algo_name in ALGORITHMS.items():
            df_algo = df_type[df_type['algorithm'] == algo_key]
            means = [
                df_algo[df_algo['tracks_rated'] == ms]['satisfaction'].dropna().mean()
                for ms in MILESTONES
            ]
            ax.plot(MILESTONES, means, marker='o', linewidth=2.5, markersize=8,
                    color=ALGO_COLORS[algo_key], label=algo_name)

        ax.set_xlabel('Liczba ocenionych utworów')
        ax.set_ylabel('Średnia satysfakcja (1-5)')
        ax.set_xticks(MILESTONES)
        ax.set_ylim(1, 5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.grid(True, axis='y', linestyle='--')
        ax.axhline(y=3, color='#aaaaaa', linestyle=':', linewidth=1.2)
        ax.legend(fontsize=9, loc='lower right')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, fname), bbox_inches='tight', dpi=150)
        plt.close()


# ============================================================================
# Eksperyment 3
# ============================================================================

def _load_genre_audio_separability(db_url: str) -> pd.DataFrame:
    """Średnia odległość euklidesowa centroidu gatunku od centroidów pozostałych gatunków."""
    engine = create_engine(db_url)
    tracks_df = pd.read_sql(
        f"SELECT track_genre, {', '.join(AUDIO_FEATURES)} FROM track", engine
    )

    scaler = StandardScaler()
    tracks_df[AUDIO_FEATURES] = scaler.fit_transform(tracks_df[AUDIO_FEATURES])

    centroids = tracks_df.groupby('track_genre')[AUDIO_FEATURES].mean()
    genres = centroids.index.tolist()
    centroid_matrix = centroids.values

    rows = []
    for i, genre in enumerate(genres):
        other_indices = [j for j in range(len(genres)) if j != i]
        distances = [
            np.linalg.norm(centroid_matrix[i] - centroid_matrix[j])
            for j in other_indices
        ]
        rows.append({
            'genre':     genre,
            'mean_dist': np.mean(distances),
            'min_dist':  np.min(distances),
        })

    return pd.DataFrame(rows).sort_values('mean_dist')


def print_genre_distance_matrix(db_url: str, latex: bool = False) -> None:
    """Drukuje macierz odległości euklidesowych między centroidami gatunków (13x13)."""
    engine = create_engine(db_url)
    tracks_df = pd.read_sql(
        f"SELECT track_genre, {', '.join(AUDIO_FEATURES)} FROM track", engine
    )

    scaler = StandardScaler()
    tracks_df[AUDIO_FEATURES] = scaler.fit_transform(tracks_df[AUDIO_FEATURES])

    centroids = tracks_df.groupby('track_genre')[AUDIO_FEATURES].mean()
    genres = centroids.index.tolist()

    dist_matrix = cdist(centroids.values, centroids.values, metric='euclidean')
    dist_df = pd.DataFrame(dist_matrix, index=genres, columns=genres).round(2)

    # Podsumowanie mean_dist per gatunek
    np.fill_diagonal(dist_matrix, np.nan)
    summary = pd.Series(np.nanmean(dist_matrix, axis=1), index=genres).sort_values(ascending=False)
    print("\n=== Średnia odległość od pozostałych gatunków ===")
    print(summary.round(3).to_string())

    print("\n=== Macierz odległości euklidesowych (13×13) ===")
    if latex:
        print(dist_df.to_latex(float_format="%.2f"))
    else:
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 200)
        print(dist_df.to_string())


def plot_exp3_audio_separability(
        metrics_df: pd.DataFrame,
        db_url: str,
        output_dir: str
) -> None:
    """Exp 3: Odrębność cech audio gatunku a Precision@10."""
    audio_sep = _load_genre_audio_separability(db_url)

    metric_rows = []
    for _, row in metrics_df[
        (metrics_df['k'] == 10) & (metrics_df['tracks_rated'] == 50)
    ].iterrows():
        for genre in row['preferred_genres'].split(','):
            metric_rows.append({
                'genre':     genre.strip(),
                'algorithm': row['algorithm'],
                'precision': row['precision'],
            })

    genre_means = (
        pd.DataFrame(metric_rows)
        .groupby(['genre', 'algorithm'])['precision']
        .mean()
        .reset_index()
    )

    df = genre_means.merge(audio_sep[['genre', 'mean_dist']], on='genre', how='left')

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True, sharex=True)
    fig.suptitle(
        'Eksperyment 3: Odrębność cech audio gatunku a Precision@10 (tracks_rated=50)',
        fontsize=13, y=1.00
    )

    for col_idx, (algo_key, algo_name) in enumerate(ALGORITHMS.items()):
        ax = axes[col_idx]
        df_a = df[df['algorithm'] == algo_key].dropna(subset=['mean_dist', 'precision'])

        if df_a.empty:
            ax.text(0.5, 0.5, 'brak danych', transform=ax.transAxes,
                    ha='center', va='center', color='#aaaaaa')
        else:
            ax.scatter(
                df_a['mean_dist'], df_a['precision'],
                color=ALGO_COLORS[algo_key], s=80, alpha=0.85,
                edgecolors='white', linewidths=0.7, zorder=3
            )

            texts = [
                ax.text(r['mean_dist'], r['precision'], r['genre'],
                        fontsize=8, color='#111111')
                for _, r in df_a.iterrows()
            ]
            adjust_text(
                texts, ax=ax,
                arrowprops=dict(arrowstyle='-', color='#bbbbbb', lw=0.5),
                expand_points=(1.4, 1.6), force_text=(0.3, 0.5)
            )

            if len(df_a) > 1:
                z = np.polyfit(df_a['mean_dist'], df_a['precision'], 1)
                xs = np.linspace(df_a['mean_dist'].min(), df_a['mean_dist'].max(), 200)
                ax.plot(xs, np.poly1d(z)(xs), '--', color='#aaaaaa',
                        linewidth=1.5, zorder=2)

                r = df_a['mean_dist'].corr(df_a['precision'])
                ax.text(
                    0.97, 0.05, f'r = {r:.2f}',
                    transform=ax.transAxes, ha='right', va='bottom',
                    fontsize=10, color='#444444',
                    bbox=dict(boxstyle='round,pad=0.3', fc='white',
                              ec='#cccccc', alpha=0.9)
                )

        ax.set_ylim(0, 1)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_title(algo_name, pad=10)
        ax.set_xlabel('Średnia odległość centroidu od innych gatunków\n(odrębność audio)')

    axes[0].set_ylabel('Precision@10')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(
        os.path.join(output_dir, 'e3_odrebnosc_wykres.pdf'),
        bbox_inches='tight', dpi=150
    )
    plt.close()
    print("✓ exp3_audio_separability.pdf")


# ============================================================================
# Główna funkcja
# ============================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Wczytywanie danych z bazy: {DATABASE_URL}")

    try:
        metrics_df = load_data(DATABASE_URL)
    except Exception as e:
        print(f"Błąd wczytywania danych: {e}")
        return

    print(f"Wczytano {len(metrics_df)} wierszy metryk\n")

    plot_exp1_metrics_per_algorithm(metrics_df, OUTPUT_DIR)
    plot_exp1_satisfaction(metrics_df, OUTPUT_DIR)
    plot_exp2_metrics_per_algorithm_and_type(metrics_df, OUTPUT_DIR)
    plot_exp2_satisfaction(metrics_df, OUTPUT_DIR)
    plot_exp3_audio_separability(metrics_df, DATABASE_URL, OUTPUT_DIR)
    # Zwykły print w konsoli
    print_genre_distance_matrix(DATABASE_URL)

    print(f"\nWszystkie wykresy zapisano w katalogu: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()