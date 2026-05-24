import math
from typing import Tuple, Callable

FEATURES = ['acousticness','danceability','energy','liveness','loudness','popularity','speechiness','tempo','valence']

class SimilarityError(Exception):
    pass

class Similarity:
    def __init__(self,artist_music: dict):
        self.data = artist_music

    def _find_track_vector(self, identifier: str) -> Tuple[str, str, list]:
        """
               identifier can be:
                   - track id (exact match)
                   - track name (exact match, first occurrence)
                   - artist::track_id or artist::track_name (custom format)
               returns (artist, track_id, feature_vector)
        """

        # direct artist::track format
        if '::' in identifier:
            artist, track_key = identifier.split('::', 1)
            artist = artist.strip()
            if artist in self.data:
                # try track_id first
                tracks = self.data[artist]
                if track_key in tracks:
                    return artist, track_key, self._features_to_vector(tracks[track_key])
                # try by name
                for tid, t in tracks.items():
                    if t.get('name') and t['name'].lower() == track_key.lower():
                        return artist, tid, self._features_to_vector(t)

        # Try as track id
        for artist, tracks in self.data.items():
            if identifier in tracks:
                return artist, identifier, self._features_to_vector(tracks[identifier])

        # Try as track name (first match)
        for artist, tracks in self.data.items():
            for tid, t in tracks.items():
                if t.get('name') and t['name'].lower() == identifier.lower():
                    return artist, tid, self._features_to_vector(t)

        # Not found
        raise SimilarityError(f"Track identifier not found: {identifier}")

    def _artist_average_vector(self, artist: str) -> list:
        if artist not in self.data:
            raise SimilarityError(f"Artist not found: {artist}")
        tracks = self.data[artist].values()
        vecs = [self._features_to_vector(t) for t in tracks]
        # average element-wise, ignoring None
        avg = []
        for i in range(len(FEATURES)):
            vals = [v[i] for v in vecs if v[i] is not None]
            avg.append(sum(vals) / len(vals) if vals else None)
        return avg

    def _features_to_vector(self, track: dict) -> list:
        vec = []
        for feat in FEATURES:
            val = track.get(feat, None)
            # loudness can be negative, keep as-is
            try:
                vec.append(float(val) if val is not None and val != '' else None)
            except Exception:
                vec.append(None)
        return vec

    def _vector_pair(self, id1: str, id2: str, mode: str = 'track') -> Tuple[list, list]:
        if mode == 'track':
            _, _, v1 = self._find_track_vector(id1)
            _, _, v2 = self._find_track_vector(id2)
            return v1, v2
        elif mode == 'artist':
            v1 = self._artist_average_vector(id1)
            v2 = self._artist_average_vector(id2)
            return v1, v2
        else:
            raise SimilarityError('mode must be either "track" or "artist"')

    # similarity functions expect numeric vectors; handle None by ignoring those dimensions
    def euclidean_similarity(self, id1: str, id2: str, mode: str = 'track') -> float:
        v1, v2 = self._vector_pair(id1, id2, mode)
        s = 0.0
        count = 0
        for a, b in zip(v1, v2):
            if a is None or b is None:
                continue
            s += (a - b) ** 2
            count += 1
        if count == 0:
            raise SimilarityError('No comparable dimensions for euclidean')
        dist = math.sqrt(s)
        # convert distance to similarity in [0,1] by 1/(1+dist)
        return 1.0 / (1.0 + dist)

    def manhattan_similarity(self, id1: str, id2: str, mode: str = 'track') -> float:
        v1, v2 = self._vector_pair(id1, id2, mode)
        s = 0.0
        count = 0
        for a, b in zip(v1, v2):
            if a is None or b is None:
                continue
            s += abs(a - b)
            count += 1
        if count == 0:
            raise SimilarityError('No comparable dimensions for manhattan')
        dist = s
        return 1.0 / (1.0 + dist)

    def cosine_similarity(self, id1: str, id2: str, mode: str = 'track') -> float:
        v1, v2 = self._vector_pair(id1, id2, mode)
        dot = 0.0
        norm1 = 0.0
        norm2 = 0.0
        for a, b in zip(v1, v2):
            if a is None or b is None:
                continue
            dot += a * b
            norm1 += a * a
            norm2 += b * b
        if norm1 == 0 or norm2 == 0:
            raise SimilarityError('No comparable dimensions for cosine')
        return dot / (math.sqrt(norm1) * math.sqrt(norm2))

    def pearson_similarity(self, id1: str, id2: str, mode: str = 'track') -> float:
        v1, v2 = self._vector_pair(id1, id2, mode)
        pairs = [(a, b) for a, b in zip(v1, v2) if a is not None and b is not None]
        if len(pairs) < 2:
            raise SimilarityError('Not enough comparable dimensions for pearson')
        xs, ys = zip(*pairs)
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
        deny = math.sqrt(sum((y - my) ** 2 for y in ys))
        if denx == 0 or deny == 0:
            raise SimilarityError('Zero variance for pearson')
        return num / (denx * deny)

    # ranking & recommendations
    def top_n_similar_tracks(self, target_id: str, n: int = 5, metric: Callable = None) -> list:
        if metric is None:
            metric = self.cosine_similarity
        results = []
        for artist, tracks in self.data.items():
            for tid in tracks.keys():
                if tid == target_id:
                    continue
                try:
                    score = metric(target_id, tid, mode='track')
                    results.append((score, artist, tid, tracks[tid].get('name')))
                except Exception:
                    continue
        results.sort(key=lambda x: x[0], reverse=True)
        return results[:n]

    def top_n_similar_artists(self, target_artist: str, n: int = 5, metric: Callable = None) -> list:
        if metric is None:
            metric = self.cosine_similarity
        if target_artist not in self.data:
            raise SimilarityError('Target artist not found')
        results = []
        for artist in self.data.keys():
            if artist == target_artist:
                continue
            try:
                score = metric(target_artist, artist, mode='artist')
                results.append((score, artist))
            except Exception:
                continue
        results.sort(key=lambda x: x[0], reverse=True)
        return results[:n]

    def recommend_for_track(self, track_id: str, n: int = 5, metric: Callable = None) -> list:
        return self.top_n_similar_tracks(track_id, n, metric)

    def recommend_for_artist(self, artist: str, n: int = 5, metric: Callable = None) -> list:
        return self.top_n_similar_artists(artist, n, metric)
