import numpy as np
import pandas as pd
from itertools import product
from scipy.sparse import coo_matrix
from implicit.als import AlternatingLeastSquares
import sqlite3

# ============================================================
# KONFIGURACJA
# ============================================================

DB_PATH = r'../instance/music.db'

GRID = {
    "factors":        [10, 50, 100, 200],
    "regularization": [0.001, 0.01, 0.1, 1.0],
    "iterations":     [20, 50, 75, 100]
}

K = 10
RANDOM_STATE = 42

# ============================================================
# LADOWANIE DANYCH
# ============================================================

def load_data():
    conn = sqlite3.connect(DB_PATH)

    ratings_df = pd.read_sql("""
        SELECT r.user_id, r.track_id, r.rating
        FROM rating r
        JOIN user u ON r.user_id = u.id
        WHERE u.username LIKE 'synth_user_%'
           OR u.username LIKE 'coverage_user_%'
    """, conn)

    users_df = pd.read_sql("""
        SELECT id AS user_id, preferred_genres
        FROM user
        WHERE preferred_genres IS NOT NULL AND preferred_genres != ''
          AND (username LIKE 'synth_user_%' OR username LIKE 'coverage_user_%')
    """, conn)

    tracks_df = pd.read_sql("""
        SELECT track_id, track_genre
        FROM track
        WHERE track_genre IS NOT NULL AND track_genre != ''
    """, conn)

    conn.close()
    return ratings_df, users_df, tracks_df


# ============================================================
# METRYKI
# ============================================================

def _is_relevant(track_genre, preferred_genres):
    if not track_genre:
        return False
    return any(g.strip() in preferred_genres for g in track_genre.split(',') if g.strip())


def precision_at_k(recommended_genres, preferred_genres):
    hits = sum(1 for tg in recommended_genres[:K] if _is_relevant(tg, preferred_genres))
    return hits / K


def map_at_k(recommended_genres, preferred_genres):
    num_relevant  = 0
    precision_sum = 0.0
    for i, tg in enumerate(recommended_genres[:K]):
        if _is_relevant(tg, preferred_genres):
            num_relevant  += 1
            precision_sum += num_relevant / (i + 1)
    return precision_sum / K


def ndcg_at_k(recommended_genres, preferred_genres):
    relevance = [1 if _is_relevant(tg, preferred_genres) else 0
                 for tg in recommended_genres[:K]]
    dcg  = sum(rel / np.log2(idx + 2) for idx, rel in enumerate(relevance))
    idcg = sum(1.0 / np.log2(idx + 2) for idx in range(K))
    return dcg / idcg if idcg > 0 else 0.0


# ============================================================
# EWALUACJA MODELU
# ============================================================

def evaluate_model(model, sparse_matrix, all_track_ids,
                   user_id_to_index, user_preferred_genres, track_genre_map):
    precisions, maps, ndcgs = [], [], []
    evaluated = 0

    for user_id, preferred_genres in user_preferred_genres.items():
        user_idx = user_id_to_index.get(user_id)
        if user_idx is None:
            continue

        user_items_row = sparse_matrix[user_idx]
        if user_items_row.nnz == 0:
            continue

        try:
            recommended_indices, _ = model.recommend(
                userid=user_idx,
                user_items=user_items_row,
                N=K,
                filter_already_liked_items=True
            )
        except Exception:
            continue

        recommended_genres = [
            track_genre_map.get(all_track_ids[idx], "")
            for idx in recommended_indices
        ]

        precisions.append(precision_at_k(recommended_genres, preferred_genres))
        maps.append(map_at_k(recommended_genres, preferred_genres))
        ndcgs.append(ndcg_at_k(recommended_genres, preferred_genres))
        evaluated += 1

    print(f"(oceniono {evaluated} uzytkownikow)", end=" ")

    return {
        "precision": np.mean(precisions) if precisions else 0.0,
        "map":       np.mean(maps)       if maps       else 0.0,
        "ndcg":      np.mean(ndcgs)      if ndcgs      else 0.0,
    }


# ============================================================
# GRID SEARCH
# ============================================================

def run_grid_search(ratings_df, users_df, tracks_df):

    track_genre_map = dict(zip(tracks_df["track_id"], tracks_df["track_genre"]))

    user_preferred_genres = {}
    for _, row in users_df.iterrows():
        genres = {g.strip() for g in row["preferred_genres"].split(',') if g.strip()}
        if genres:
            user_preferred_genres[row["user_id"]] = genres

    all_user_ids      = ratings_df["user_id"].unique().tolist()
    all_track_ids     = ratings_df["track_id"].unique().tolist()
    user_id_to_index  = {uid: idx for idx, uid in enumerate(all_user_ids)}
    track_id_to_index = {tid: idx for idx, tid in enumerate(all_track_ids)}
    n_users  = len(all_user_ids)
    n_tracks = len(all_track_ids)

    d = ratings_df.copy()
    d["u_idx"] = d["user_id"].map(user_id_to_index)
    d["t_idx"] = d["track_id"].map(track_id_to_index)
    d = d.dropna(subset=["u_idx", "t_idx"])
    d["u_idx"] = d["u_idx"].astype(int)
    d["t_idx"] = d["t_idx"].astype(int)

    sparse_matrix = coo_matrix(
        (d["rating"].values, (d["u_idx"].values, d["t_idx"].values)),
        shape=(n_users, n_tracks)
    ).tocsr()

    print(f"Macierz: {n_users} x {n_tracks} ({sparse_matrix.nnz} niezerowych elementow)")
    print(f"Uzytkownikow do ewaluacji: {len(user_preferred_genres)}\n")

    param_combinations = list(product(
        GRID["factors"],
        GRID["regularization"],
        GRID["iterations"]
    ))

    print(f"Grid search: {len(param_combinations)} kombinacji parametrow")
    print(f"Kryterium optymalizacji: NDCG@{K}\n")
    print("-" * 80)

    all_results = []

    for i, (factors, regularization, iterations) in enumerate(param_combinations, 1):
        print(f"[{i:>3}/{len(param_combinations)}] "
              f"factors={factors:>3}, reg={regularization:.3f}, iter={iterations:>3} ...",
              end=" ", flush=True)

        model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=RANDOM_STATE
        )
        model.fit(sparse_matrix, show_progress=False)

        metrics = evaluate_model(
            model, sparse_matrix, all_track_ids,
            user_id_to_index, user_preferred_genres, track_genre_map
        )

        print(f"NDCG@{K}={metrics['ndcg']:.4f}  "
              f"P@{K}={metrics['precision']:.4f}  "
              f"MAP@{K}={metrics['map']:.4f}")

        all_results.append({
            "factors":        factors,
            "regularization": regularization,
            "iterations":     iterations,
            "ndcg@10":        metrics["ndcg"],
            "precision@10":   metrics["precision"],
            "map@10":         metrics["map"],
        })

    results_df = pd.DataFrame(all_results).sort_values("ndcg@10", ascending=False)

    print("\n" + "=" * 80)
    print("TOP 10 KOMBINACJI (wg NDCG@10):")
    print("=" * 80)
    print(results_df.head(10).to_string(index=False, float_format="%.4f"))

    print("\n" + "=" * 80)
    print("NAJLEPSZA KOMBINACJA:")
    best = results_df.iloc[0]
    print(f"  factors        = {int(best['factors'])}")
    print(f"  regularization = {best['regularization']}")
    print(f"  iterations     = {int(best['iterations'])}")
    print(f"  NDCG@10        = {best['ndcg@10']:.4f}")
    print(f"  Precision@10   = {best['precision@10']:.4f}")
    print(f"  MAP@10         = {best['map@10']:.4f}")

    output_path = "als_grid_search_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\nPelne wyniki zapisane do: {output_path}")

    return results_df


if __name__ == "__main__":
    print("Ladowanie danych z bazy...")
    ratings_df, users_df, tracks_df = load_data()
    print(f"Oceny syntetycznych: {len(ratings_df)} wierszy, "
          f"{ratings_df['user_id'].nunique()} uzytkownikow")
    print(f"Utwory z gatunkami:  {len(tracks_df)}")
    run_grid_search(ratings_df, users_df, tracks_df)
