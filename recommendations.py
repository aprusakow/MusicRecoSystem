import logging
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from scipy.sparse import coo_matrix
from implicit.als import AlternatingLeastSquares
from models import User, Track, Rating, Metrics
from flask import session
from collections import defaultdict

TOP_N = 10
TOP_N_OFFLINE = 50
EVAL_K_VALUES = [10, 20, 30, 50]
MAX_TRACKS_PER_ARTIST = 3

# ============================================================================
# KONFIGURACJA LOGOWANIA
# ============================================================================

main_logger = logging.getLogger('MAIN')
main_logger.setLevel(logging.DEBUG)

cbf_logger = logging.getLogger('CBF')
cbf_logger.setLevel(logging.DEBUG)

cf_logger = logging.getLogger('CF')
cf_logger.setLevel(logging.DEBUG)

hybrid_logger = logging.getLogger('HYBRID')
hybrid_logger.setLevel(logging.DEBUG)

metrics_logger = logging.getLogger('METRICS')
metrics_logger.setLevel(logging.INFO)

_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

for _logger in [main_logger, cbf_logger, cf_logger, hybrid_logger, metrics_logger]:
    _logger.addHandler(_handler)
    _logger.propagate = False


# ============================================================================
# FUNKCJE POMOCNICZE
# ============================================================================

def apply_artist_diversity_filter(
        recommendations,
        max_per_artist=MAX_TRACKS_PER_ARTIST,
        target_count=TOP_N_OFFLINE
):
    """
    Filtruje listę rekomendacji w celu zapewnienia różnorodności artystów.

    Dla każdego utworu wyodrębniani są wszyscy artyści (rozdzieleni przecinkiem).
    Utwór zostaje dodany do wynikowej listy tylko wtedy, gdy żaden z jego artystów
    nie przekroczył dopuszczalnego limitu wystąpień.

    Args:
        recommendations: Lista krotek (Track, score) posortowana malejąco.
        max_per_artist: Maksymalna liczba utworów jednego artysty na liście wynikowej.
        target_count: Docelowa liczba rekomendacji na wyjściu.

    Returns:
        list: Przefiltrowana lista krotek (Track, score).
    """

    artist_count = defaultdict(int)
    diverse_recommendations = []

    for track, score in recommendations:
        all_artists = (
            [a.strip().lower() for a in track.artists.split(',')]
            if track.artists else ['unknown']
        )

        if all(artist_count[a] < max_per_artist for a in all_artists):
            diverse_recommendations.append((track, score))
            for artist in all_artists:
                artist_count[artist] += 1

            if len(diverse_recommendations) >= target_count:
                break

    if diverse_recommendations:
        unique_artists = len(artist_count)
        avg_tracks = len(diverse_recommendations) / unique_artists
        main_logger.debug(
            f"Diversity: {len(diverse_recommendations)} utworów od "
            f"{unique_artists} artystów (śr. {avg_tracks:.1f} na artystę)"
        )

    return diverse_recommendations


def log_algorithm_details(
        algorithm_name,
        user_id,
        recommendations,
        all_recommendations,
        tracks,
        preferred_genres,
        excluded_track_ids
):
    """
    Rejestruje szczegóły rekomendacji oraz oblicza i zapisuje metryki jakości.

    Loguje listę rekomendowanych utworów wraz z informacją o zgodności gatunkowej.
    Oblicza metryki Precision@K, Recall@K, MAP@K oraz NDCG@K dla wartości K
    z EVAL_K_VALUES i zapisuje je w sesji Flask.

    Args:
        algorithm_name: Nazwa algorytmu ("CF", "CBF", "Hybrid").
        user_id: Identyfikator użytkownika.
        recommendations: Lista TOP_N rekomendacji do wyświetlenia.
        all_recommendations: Lista TOP_N_OFFLINE rekomendacji do obliczenia metryk.
        tracks: Pełna lista utworów w bazie danych.
        preferred_genres: Lista preferowanych gatunków użytkownika.
        excluded_track_ids: Zbiór track_id wykluczonych z rekomendacji.
    """

    candidate_tracks = [t for t in tracks if t.track_id not in excluded_track_ids]

    metrics_logger.info("=" * 60)
    metrics_logger.info(f"REKOMENDACJE {algorithm_name} dla użytkownika {user_id}:")
    metrics_logger.info("=" * 60)

    genres_outside_preferences = set()
    outside_tracks = []
    artist_distribution = defaultdict(int)

    for i, track in enumerate(recommendations):
        genres = [g.strip() for g in track.track_genre.split(',')] if track.track_genre else []
        is_preferred = any(genre in preferred_genres for genre in genres)
        artist_name = track.artists.strip() if track.artists else "Unknown"
        artist_distribution[artist_name] += 1

        metrics_logger.info(
            f"  {i + 1:2d}. {track.track_name[:40]:40s} | "
            f"{track.artists[:25]:25s} | "
            f"Gatunek: {track.track_genre:10s} | "
            f"Czy gatunek jest preferowany?: {'Tak' if is_preferred else 'Nie'}"
        )

        if not is_preferred:
            genres_outside_preferences.update(genres)
            outside_tracks.append((track.track_name, genres))

    metrics_logger.info("=" * 60)
    metrics_logger.info(f"Utworów łącznie: {len(recommendations)}")
    metrics_logger.info(f"Utworów z preferowanych gatunków: {len(recommendations) - len(outside_tracks)}")
    metrics_logger.info(f"Utworów spoza preferowanych: {len(outside_tracks)}")
    metrics_logger.info(f"Unikalnych artystów: {len(artist_distribution)}")

    if artist_distribution:
        max_from_one = max(artist_distribution.values())
        metrics_logger.info(f"Maksymalnie utworów od jednego artysty: {max_from_one}")
        top_artists = sorted(artist_distribution.items(), key=lambda x: x[1], reverse=True)[:5]
        metrics_logger.info("Top 5 artystów w rekomendacjach:")
        for artist, count in top_artists:
            metrics_logger.info(f"  - {artist}: {count} utworów")

    metrics_logger.info("=" * 60)

    try:
        metrics = calculate_metrics(
            all_recommendations, preferred_genres, candidate_tracks, algorithm_name
        )
        log_metrics_trend(metrics, algorithm_name)
        session[f'{algorithm_name.lower()}_metrics'] = metrics
    except Exception as e:
        metrics_logger.exception(f"{algorithm_name}: Błąd podczas obliczania metryk: {e}")


# ============================================================================
# COLLABORATIVE FILTERING
# ============================================================================

def collaborative_filtering(
        user_id,
        user_ratings,
        tracks,
        random_tracks_ids=None,
        factors=50,
        regularization=0.001,
        iterations=50,
        called_by_hybrid=False,
        n=TOP_N,
):
    """
    Generuje rekomendacje metodą filtrowania kolaboratywnego z użyciem algorytmu ALS.

    Na podstawie macierzy ocen wszystkich użytkowników model ALS wyznacza wektory
    cech ukrytych dla użytkowników i utworów, a następnie przewiduje oceny dla
    nieocenionych dotychczas utworów.

    Args:
        user_id: Identyfikator użytkownika.
        user_ratings: Lista krotek (user_id, track_id, rating) dla wszystkich użytkowników.
        tracks: Pełna lista utworów w bazie danych.
        random_tracks_ids: Identyfikatory utworów do wykluczenia.
        factors: Liczba czynników ukrytych modelu ALS.
        regularization: Parametr regularyzacji modelu ALS.
        iterations: Liczba iteracji treningu modelu ALS.
        called_by_hybrid: Flaga pomijająca logowanie metryk przy wywołaniu z hybrydowego.

    Returns:
        list: Lista n rekomendowanych obiektów Track.
    """
    cf_logger.debug(f"=== CF START === user_id={user_id}")

    try:
        user = User.query.get(user_id)
        if not user:
            cf_logger.error(f"Użytkownik {user_id} nie istnieje w bazie!")
            return []

        if not tracks:
            cf_logger.warning("Brak utworów w bazie danych!")
            return []

        if not user_ratings:
            cf_logger.warning("Brak ocen w systemie!")
            return []

        user_rating_count = sum(1 for r in user_ratings if r[0] == user_id)
        if user_rating_count == 0:
            cf_logger.warning(f"Użytkownik {user_id} nie ma żadnych ocen!")
            return []

        cf_logger.info(f"Użytkownik {user_id} ma {user_rating_count} ocen")

        ratings_df = pd.DataFrame(user_ratings, columns=['user_id', 'track_id', 'rating'])

        existing_user_ids = {u.id for u in User.query.all()}
        existing_track_ids = {t.track_id for t in tracks}
        ratings_df = ratings_df[
            ratings_df['user_id'].isin(existing_user_ids) &
            ratings_df['track_id'].isin(existing_track_ids)
        ]

        cf_logger.debug(
            f"DataFrame ocen: {len(ratings_df)} wierszy, "
            f"{ratings_df['user_id'].nunique()} użytkowników, "
            f"{ratings_df['track_id'].nunique()} utworów"
        )

        user_item_matrix = ratings_df.pivot_table(
            index='user_id', columns='track_id', values='rating'
        ).fillna(0)

        if user_id not in user_item_matrix.index:
            cf_logger.error(f"Użytkownik {user_id} nie znaleziony w macierzy!")
            return []

        cf_logger.debug(
            f"Macierz user-item: {user_item_matrix.shape} "
            f"({user_item_matrix.shape[0]} users x {user_item_matrix.shape[1]} tracks)"
        )

        total_cells = user_item_matrix.shape[0] * user_item_matrix.shape[1]
        non_zero_cells = (user_item_matrix != 0).sum().sum()
        cf_logger.debug(f"Gęstość macierzy: {non_zero_cells / total_cells * 100:.2f}%")

        all_user_ids = user_item_matrix.index.tolist()
        all_track_ids = user_item_matrix.columns.tolist()

        user_id_to_index = {uid: idx for idx, uid in enumerate(all_user_ids)}
        track_id_to_index = {tid: idx for idx, tid in enumerate(all_track_ids)}

        ratings_df['user_index'] = ratings_df['user_id'].map(user_id_to_index)
        ratings_df['track_index'] = ratings_df['track_id'].map(track_id_to_index)
        ratings_df = ratings_df.dropna(subset=['user_index', 'track_index'])
        ratings_df['user_index'] = ratings_df['user_index'].astype(int)
        ratings_df['track_index'] = ratings_df['track_index'].astype(int)

        sparse_user_item = coo_matrix(
            (
                ratings_df['rating'].values,
                (ratings_df['user_index'].values, ratings_df['track_index'].values)
            ),
            shape=(len(all_user_ids), len(all_track_ids))
        ).tocsr()

        cf_logger.debug(f"Sparse matrix: shape={sparse_user_item.shape}, non-zero={sparse_user_item.nnz}")
        cf_logger.info(f"Rozpoczynam trening ALS (factors={factors}, reg={regularization}, iter={iterations})")

        model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=42
        )
        model.fit(sparse_user_item)
        cf_logger.info("Model ALS wytrenowany pomyślnie")

        current_user_index = user_id_to_index[user_id]
        user_items_row = sparse_user_item[current_user_index]
        n_recommendations = min(TOP_N_OFFLINE * 3, len(all_track_ids))

        recommended_indices, scores = model.recommend(
            userid=current_user_index,
            user_items=user_items_row,
            N=n_recommendations,
            filter_already_liked_items=True
        )

        cf_logger.debug(f"ALS zwrócił {len(recommended_indices)} rekomendacji")

        track_dict = {t.track_id: t for t in tracks}
        recommended_with_scores = [
            (track_dict[all_track_ids[idx]], scores[i])
            for i, idx in enumerate(recommended_indices)
            if all_track_ids[idx] in track_dict
        ]

        cf_logger.debug(f"Znaleziono {len(recommended_with_scores)} utworów w bazie")

        user_rated_track_ids = {r.track_id for r in Rating.query.filter_by(user_id=user_id).all()}
        excluded_track_ids = user_rated_track_ids.copy()
        if random_tracks_ids:
            excluded_track_ids.update(random_tracks_ids)


        filtered_recommendations = [
            (track, score) for track, score in recommended_with_scores
            if track.track_id not in excluded_track_ids
        ]

        cf_logger.debug(f"Po filtracji: {len(filtered_recommendations)} utworów")

        diverse_recommendations = apply_artist_diversity_filter(
            filtered_recommendations,
            max_per_artist=MAX_TRACKS_PER_ARTIST,
            target_count=TOP_N_OFFLINE
        )

        cf_logger.info(f"Po filtracji artystów: {len(diverse_recommendations)} utworów")

        diverse_recommendations.sort(key=lambda x: x[1], reverse=True)
        final_recommendations = [track for track, _ in diverse_recommendations[:TOP_N_OFFLINE]]

        if not called_by_hybrid:
            preferred_genres = (
                [g.strip() for g in user.preferred_genres.split(',')]
                if user.preferred_genres else []
            )
            log_algorithm_details(
                algorithm_name="CF",
                user_id=user_id,
                recommendations=final_recommendations[:TOP_N],
                all_recommendations=final_recommendations[:TOP_N_OFFLINE],
                tracks=tracks,
                preferred_genres=preferred_genres,
                excluded_track_ids=excluded_track_ids
            )

        cf_logger.debug("=== CF END ===")
        return final_recommendations[:n]

    except Exception as e:
        cf_logger.exception(f"BŁĄD KRYTYCZNY: {e}")
        return []


# ============================================================================
# CONTENT-BASED FILTERING
# ============================================================================

def content_based_filtering(
        user_id,
        tracks,
        random_tracks_ids=None,
        called_by_hybrid=False,
        n=TOP_N,
):
    """
    Generuje rekomendacje metodą filtrowania opartego na treści.

    Na podstawie ocenionych przez użytkownika utworów budowany jest profil
    użytkownika jako ważona suma znormalizowanych wektorów cech audio.
    Następnie obliczane jest podobieństwo cosinusowe między profilem
    a wszystkimi utworami w bazie.

    Args:
        user_id: Identyfikator użytkownika.
        tracks: Pełna lista utworów w bazie danych.
        random_tracks_ids: Identyfikatory utworów do wykluczenia.
        called_by_hybrid: Flaga pomijająca logowanie metryk przy wywołaniu z hybrydowego.

    Returns:
        list: Lista n rekomendowanych obiektów Track.
    """
    cbf_logger.debug(f"=== CBF START === user_id={user_id}")

    try:
        user = User.query.get(user_id)
        if not user:
            cbf_logger.error(f"Użytkownik {user_id} nie istnieje w bazie")
            return []

        if not tracks:
            cbf_logger.warning("Brak utworów w bazie danych")
            return []

        user_ratings = Rating.query.filter_by(user_id=user_id).all()
        if not user_ratings:
            cbf_logger.warning(f"Użytkownik {user_id} nie ma żadnych ocen")
            return []

        cbf_logger.info(f"Użytkownik {user_id} ma {len(user_ratings)} ocen")

        preferred_genres = (
            [g.strip() for g in user.preferred_genres.split(',')]
            if user.preferred_genres else []
        )
        cbf_logger.debug(f"Preferowane gatunki: {preferred_genres}")

        tracks_df = pd.DataFrame([
            (
                track.track_id, track.track_name, track.artists, track.track_genre,
                track.popularity, int(track.explicit) if track.explicit is not None else 0,
                track.danceability, track.energy, track.key, track.loudness, track.mode,
                track.speechiness, track.acousticness, track.instrumentalness,
                track.liveness, track.valence, track.tempo
            )
            for track in tracks
        ], columns=[
            'track_id', 'track_name', 'artists', 'track_genre', 'popularity',
            'explicit', 'danceability', 'energy', 'key', 'loudness', 'mode',
            'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
        ])

        cbf_logger.debug(f"DataFrame utworów: {len(tracks_df)} wierszy")

        numerical_features = [
            'popularity', 'explicit', 'danceability', 'energy', 'key',
            'loudness', 'mode', 'speechiness', 'acousticness',
            'instrumentalness', 'liveness', 'valence', 'tempo'
        ]

        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(tracks_df[numerical_features])
        cbf_logger.debug(f"Kształt przeskalowanych cech: {scaled_features.shape}")

        user_rated_track_ids = [r.track_id for r in user_ratings]
        user_rating_values = [r.rating for r in user_ratings]
        track_dict = {t.track_id: t for t in tracks}

        user_profile = np.zeros(scaled_features.shape[1])
        successful_ratings = 0

        for track_id, rating in zip(user_rated_track_ids, user_rating_values):
            try:
                track_index = tracks_df[tracks_df['track_id'] == track_id].index[0]
                user_profile += scaled_features[track_index] * rating
                successful_ratings += 1
            except IndexError:
                cbf_logger.warning(f"Nie znaleziono track ID {track_id} w DataFrame")

        if successful_ratings == 0:
            cbf_logger.error("Nie udało się zbudować profilu użytkownika")
            return []

        norm = np.linalg.norm(user_profile)
        if norm > 0:
            user_profile = user_profile / norm

        cbf_logger.debug(f"Profil użytkownika zbudowano z {successful_ratings}/{len(user_ratings)} ocen")

        similarities = cosine_similarity(user_profile.reshape(1, -1), scaled_features).flatten()
        cbf_logger.debug(f"Obliczono podobieństwa dla {len(similarities)} utworów")

        user_rated_track_ids_set = set(user_rated_track_ids)
        excluded_track_ids = user_rated_track_ids_set.copy()
        if random_tracks_ids:
            excluded_track_ids.update(random_tracks_ids)


        excluded_mask = tracks_df['track_id'].isin(excluded_track_ids)
        similarities[excluded_mask] = -1

        sorted_indices = np.argsort(similarities)[::-1]
        valid_indices = [idx for idx in sorted_indices if similarities[idx] > 0]
        top_indices = valid_indices[:TOP_N_OFFLINE * 3]

        recommendations_with_scores = [
            (track_dict[tracks_df.iloc[idx]['track_id']], similarities[idx])
            for idx in top_indices
            if tracks_df.iloc[idx]['track_id'] in track_dict
        ]

        cbf_logger.debug(f"Przekonwertowano {len(recommendations_with_scores)} indeksów na obiekty Track")

        diverse_recommendations = apply_artist_diversity_filter(
            recommendations_with_scores,
            max_per_artist=MAX_TRACKS_PER_ARTIST,
            target_count=TOP_N_OFFLINE
        )

        cbf_logger.info(f"Po filtracji artystów: {len(diverse_recommendations)} utworów")

        diverse_recommendations.sort(key=lambda x: x[1], reverse=True)
        final_recommendations = [track for track, _ in diverse_recommendations[:TOP_N_OFFLINE]]

        if not called_by_hybrid:
            log_algorithm_details(
                algorithm_name="CBF",
                user_id=user_id,
                recommendations=final_recommendations[:TOP_N],
                all_recommendations=final_recommendations[:TOP_N_OFFLINE],
                tracks=tracks,
                preferred_genres=preferred_genres,
                excluded_track_ids=excluded_track_ids
            )

        cbf_logger.debug("=== CBF END ===")
        return final_recommendations[:n]

    except Exception as e:
        cbf_logger.exception(f"BŁĄD KRYTYCZNY: {e}")
        return []


# ============================================================================
# HYBRID RECOMMENDATION
# ============================================================================

def hybrid_recommendation(
        user_id,
        random_tracks_ids=None,
        factors=50,
        regularization=0.001,
        iterations=50,
):
    """
    Generuje rekomendacje metodą hybrydową łączącą CBF i CF.

    Wagi obu algorytmów są wyznaczane dynamicznie na podstawie ostatniej oceny
    satysfakcji użytkownika. Przy braku ocen satysfakcji stosowane są równe wagi
    (0.5 / 0.5). Łączenie wyników odbywa się przez ważone sumowanie znormalizowanych
    rang z list rekomendacji obu algorytmów. Domyślnie używa się tych samych parametrów
    ALS co w CF, ale można je dostosować.

    Args:
        user_id: Identyfikator użytkownika.
        random_tracks_ids: Identyfikatory utworów do wykluczenia.
        factors: Liczba czynników ukrytych modelu ALS (przekazywana do CF).
        regularization: Parametr regularyzacji modelu ALS (przekazywana do CF).
        iterations: Liczba iteracji treningu ALS (przekazywana do CF).

    Returns:
        list: Lista TOP_N rekomendowanych obiektów Track.
    """
    hybrid_logger.debug(f"=== HYBRID START === user_id={user_id}")

    try:
        user = User.query.get(user_id)
        if not user:
            hybrid_logger.error(f"Użytkownik {user_id} nie istnieje.")
            return []

        tracks = Track.query.all()
        if not tracks:
            hybrid_logger.warning("Brak utworów w bazie danych.")
            return []

        user_ratings_tuples = [(r.user_id, r.track_id, r.rating) for r in Rating.query.all()]

        cbf_satisfaction_obj = Metrics.query.filter_by(
            user_id=user_id, algorithm='content_based'
        ).order_by(Metrics.id.desc()).first()

        cf_satisfaction_obj = Metrics.query.filter_by(
            user_id=user_id, algorithm='collaborative'
        ).order_by(Metrics.id.desc()).first()

        cbf_satisfaction = cbf_satisfaction_obj.satisfaction if cbf_satisfaction_obj else None
        cf_satisfaction = cf_satisfaction_obj.satisfaction if cf_satisfaction_obj else None

        cbf_weight, cf_weight = 0.5, 0.5

        if cbf_satisfaction is not None and cf_satisfaction is not None:
            cbf_norm = cbf_satisfaction / 5.0
            cf_norm = cf_satisfaction / 5.0
            total = cbf_norm + cf_norm
            if total > 0:
                cbf_weight = cbf_norm / total
                cf_weight = cf_norm / total

        hybrid_logger.debug(f"Satysfakcje: CBF={cbf_satisfaction}, CF={cf_satisfaction}")
        hybrid_logger.info(f"Wagi: CBF={cbf_weight:.2f}, CF={cf_weight:.2f}")

        cbf_logger.setLevel(logging.WARNING)
        cf_logger.setLevel(logging.WARNING)
        main_logger.setLevel(logging.WARNING)

        cbf_recommendations = content_based_filtering(
            user_id=user_id,
            tracks=tracks,
            random_tracks_ids=random_tracks_ids,
            called_by_hybrid=True,
            n=TOP_N_OFFLINE,
        )

        cf_recommendations = collaborative_filtering(
            user_id=user_id,
            user_ratings=user_ratings_tuples,
            tracks=tracks,
            random_tracks_ids=random_tracks_ids,
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            called_by_hybrid=True,
            n=TOP_N_OFFLINE,
        )

        hybrid_logger.debug(
            f"Otrzymano {len(cbf_recommendations)} z CBF, "
            f"{len(cf_recommendations)} z CF"
        )

        cbf_dict = {
            track.track_id: (len(cbf_recommendations) - i) / len(cbf_recommendations)
            for i, track in enumerate(cbf_recommendations)
        } if cbf_recommendations else {}

        cf_dict = {
            track.track_id: (len(cf_recommendations) - i) / len(cf_recommendations)
            for i, track in enumerate(cf_recommendations)
        } if cf_recommendations else {}


        user_rated_track_ids = {r.track_id for r in Rating.query.filter_by(user_id=user_id).all()}
        excluded_track_ids = user_rated_track_ids.copy()
        if random_tracks_ids:
            excluded_track_ids.update(random_tracks_ids)

        hybrid_scores = [
            (track, cbf_weight * cbf_dict.get(track.track_id, 0.0) +
             cf_weight * cf_dict.get(track.track_id, 0.0))
            for track in tracks
            if track.track_id not in excluded_track_ids
        ]
        hybrid_scores = [(t, s) for t, s in hybrid_scores if s > 0]

        hybrid_logger.debug(f"Obliczono score dla {len(hybrid_scores)} utworów")

        hybrid_scores.sort(key=lambda x: x[1], reverse=True)

        diverse_recommendations = apply_artist_diversity_filter(
            hybrid_scores,
            max_per_artist=MAX_TRACKS_PER_ARTIST,
            target_count=TOP_N_OFFLINE
        )

        cbf_logger.setLevel(logging.DEBUG)
        cf_logger.setLevel(logging.DEBUG)
        main_logger.setLevel(logging.DEBUG)

        hybrid_logger.info(f"Po filtracji artystów: {len(diverse_recommendations)} utworów")

        diverse_recommendations.sort(key=lambda x: x[1], reverse=True)
        final_recommendations = [track for track, _ in diverse_recommendations[:TOP_N_OFFLINE]]

        preferred_genres = (
            [g.strip() for g in user.preferred_genres.split(',')]
            if user.preferred_genres else []
        )

        log_algorithm_details(
            algorithm_name="Hybrid",
            user_id=user_id,
            recommendations=final_recommendations[:TOP_N],
            all_recommendations=final_recommendations[:TOP_N_OFFLINE],
            tracks=tracks,
            preferred_genres=preferred_genres,
            excluded_track_ids=excluded_track_ids
        )

        hybrid_logger.debug("=== HYBRID END ===")
        return final_recommendations[:TOP_N]

    except Exception as e:
        hybrid_logger.exception(f"BŁĄD KRYTYCZNY: {e}")
        return []


# ============================================================================
# FUNKCJE METRYK
# ============================================================================

def calculate_precision_at_k(recommended_tracks, preferred_genres, k):
    """
    Oblicza Precision@K dla listy rekomendacji.

    Args:
        recommended_tracks: Lista rekomendowanych obiektów Track.
        preferred_genres: Lista preferowanych gatunków użytkownika.
        k: Liczba rozważanych rekomendacji.

    Returns:
        float: Wartość Precision@K z zakresu [0, 1].
    """
    hits = sum(
        1 for track in recommended_tracks[:k]
        if any(g.strip() in preferred_genres for g in track.track_genre.split(',') if track.track_genre)
    )
    return hits / k if k else 0


def calculate_recall_at_k(recommended_tracks, preferred_genres, k, all_tracks):
    """
    Oblicza Recall@K dla listy rekomendacji.

    Args:
        recommended_tracks: Lista rekomendowanych obiektów Track.
        preferred_genres: Lista preferowanych gatunków użytkownika.
        k: Liczba rozważanych rekomendacji.
        all_tracks: Pełna lista kandydatów (bez wykluczonych).

    Returns:
        float: Wartość Recall@K z zakresu [0, 1].
    """
    hits = sum(
        1 for track in recommended_tracks[:k]
        if any(g.strip() in preferred_genres for g in track.track_genre.split(',') if track.track_genre)
    )
    relevant_count = sum(
        1 for track in all_tracks
        if any(g.strip() in preferred_genres for g in track.track_genre.split(',') if track.track_genre)
    )
    return hits / relevant_count if relevant_count else 0


def calculate_map(recommended_tracks, preferred_genres, k):
    """
    Oblicza Mean Average Precision (MAP@K) dla listy rekomendacji.

    Args:
        recommended_tracks: Lista rekomendowanych obiektów Track.
        preferred_genres: Lista preferowanych gatunków użytkownika.
        k: Liczba rozważanych rekomendacji.

    Returns:
        float: Wartość MAP@K z zakresu [0, 1].
    """
    precisions = []
    num_relevant = 0
    for i, track in enumerate(recommended_tracks[:k]):
        genres = [g.strip() for g in track.track_genre.split(',')] if track.track_genre else []
        if any(g in preferred_genres for g in genres):
            num_relevant += 1
            precisions.append(num_relevant / (i + 1))
    return sum(precisions) / k if k > 0 else 0


def calculate_ndcg(recommended_tracks, preferred_genres, k):
    """
    Oblicza Normalized Discounted Cumulative Gain (NDCG@K) dla listy rekomendacji.

    Args:
        recommended_tracks: Lista rekomendowanych obiektów Track.
        preferred_genres: Lista preferowanych gatunków użytkownika.
        k: Liczba rozważanych rekomendacji.

    Returns:
        float: Wartość NDCG@K z zakresu [0, 1].
    """
    relevance = [
        1 if any(g.strip() in preferred_genres for g in track.track_genre.split(',') if track.track_genre) else 0
        for track in recommended_tracks[:k]
    ]
    dcg = sum(rel / np.log2(idx + 2) for idx, rel in enumerate(relevance))
    idcg = sum(1 / np.log2(idx + 2) for idx in range(k))
    return dcg / idcg if idcg > 0 else 0


def calculate_metrics(recommended_tracks, preferred_genres, candidate_tracks, algorithm_name):
    """
    Oblicza zestaw metryk jakości rekomendacji dla wszystkich wartości K.

    Dla każdej wartości K z EVAL_K_VALUES obliczane są Precision@K, Recall@K,
    MAP@K oraz NDCG@K.

    Args:
        recommended_tracks: Lista rekomendowanych obiektów Track.
        preferred_genres: Lista preferowanych gatunków użytkownika.
        candidate_tracks: Pełna lista kandydatów (bez wykluczonych).
        algorithm_name: Nazwa algorytmu używana w logach.

    Returns:
        dict: Słownik {k: {"precision": ..., "recall": ..., "map": ..., "ndcg": ...}}.
    """
    metrics_per_k = {}
    for k in EVAL_K_VALUES:
        precision_at_k = calculate_precision_at_k(recommended_tracks, preferred_genres, k)
        recall_at_k = calculate_recall_at_k(recommended_tracks, preferred_genres, k, candidate_tracks)
        map_score = calculate_map(recommended_tracks, preferred_genres, k)
        ndcg = calculate_ndcg(recommended_tracks, preferred_genres, k)

        metrics_per_k[k] = {
            "precision": precision_at_k,
            "recall": recall_at_k,
            "map": map_score,
            "ndcg": ndcg,
        }

        metrics_logger.info(f"Metryki dla K={k}:")
        metrics_logger.info(f"{algorithm_name}: Precision@{k}: {precision_at_k}")
        metrics_logger.info(f"{algorithm_name}: Recall@{k}: {recall_at_k}")
        metrics_logger.info(f"{algorithm_name}: MAP: {map_score}")
        metrics_logger.info(f"{algorithm_name}: NDCG: {ndcg}")

    return metrics_per_k


def log_metrics_trend(metrics_per_k, algorithm_name):
    """
    Rejestruje trendy metryk w zależności od wartości K.

    Args:
        metrics_per_k: Słownik metryk zwrócony przez calculate_metrics.
        algorithm_name: Nazwa algorytmu używana w logach.
    """
    precisions = [m["precision"] for m in metrics_per_k.values()]
    recalls = [m["recall"] for m in metrics_per_k.values()]
    maps = [m["map"] for m in metrics_per_k.values()]
    ndcgs = [m["ndcg"] for m in metrics_per_k.values()]

    metrics_logger.info(
        f"[TREND (od K=10 do K=50)] {algorithm_name}: "
        f"Precision: "
        f"({min(precisions)} -> {max(precisions)}), "
        f"Recall: "
        f"({min(recalls)} -> {max(recalls)}), "
        f"MAP: "
        f"({min(maps)} -> {max(maps)}), "
        f"NDCG: "
        f"({min(ndcgs)} -> {max(ndcgs)})"
    )