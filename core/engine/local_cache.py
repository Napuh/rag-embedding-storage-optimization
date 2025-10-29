"""Local file-based cache for embeddings using NumPy NPZ format."""
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


class LocalFileCache:
    """
    Local file-based cache for embeddings that mimics Qdrant's interface.
    
    Structure:
        embeddings_cache/
            <model_name>/
                <collection_name>/
                    embeddings.npz  # Contains hash->embedding mapping
                    metadata.json   # Collection metadata
    """
    
    def __init__(self, base_path: str = "embeddings_cache"):
        """
        Initialize the local file cache.
        
        Args:
            base_path: Base directory for storing embeddings cache
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(exist_ok=True, parents=True)
        self._cache: Dict[str, Dict[int, np.ndarray]] = {}  # In-memory cache per collection
        self._dirty: Dict[str, bool] = {}  # Track which collections need saving
        self._last_save_size: Dict[str, int] = {}  # Track size at last save
        
    def _sanitize_name(self, name: str) -> str:
        """Sanitize model/collection names for filesystem."""
        return name.replace("/", "_").replace("\\", "_")
    
    def _get_collection_path(self, collection_name: str) -> Path:
        """Get the path for a collection directory."""
        return self.base_path / self._sanitize_name(collection_name)
    
    def _get_embeddings_file(self, collection_name: str) -> Path:
        """Get the path for embeddings file."""
        return self._get_collection_path(collection_name) / "embeddings.npz"
    
    def _get_metadata_file(self, collection_name: str) -> Path:
        """Get the path for metadata file."""
        return self._get_collection_path(collection_name) / "metadata.json"
    
    def _load_collection(self, collection_name: str) -> None:
        """Load a collection from disk into memory if not already loaded."""
        if collection_name in self._cache:
            return
            
        embeddings_file = self._get_embeddings_file(collection_name)
        
        if embeddings_file.exists():
            try:
                # Load NPZ file - keys are string representations of hashes
                data = np.load(embeddings_file)
                self._cache[collection_name] = {
                    int(key): data[key] for key in data.files
                }
            except (EOFError, ValueError, OSError, Exception) as e:
                # File is corrupted or incomplete, start fresh
                print(f"Warning: Corrupted cache file for {collection_name}, starting fresh. Error: {e}")
                self._cache[collection_name] = {}
                # Remove the corrupted file
                try:
                    embeddings_file.unlink()
                    metadata_file = self._get_metadata_file(collection_name)
                    if metadata_file.exists():
                        metadata_file.unlink()
                except OSError:
                    pass  # Ignore file deletion errors
        else:
            self._cache[collection_name] = {}
        
        self._dirty[collection_name] = False
    
    def _save_collection(self, collection_name: str, force: bool = False) -> None:
        """
        Save a collection from memory to disk using atomic write.
        
        Args:
            collection_name: Name of the collection to save
            force: Force save even if not dirty
        """
        if not force and not self._dirty.get(collection_name, False):
            return
            
        # Convert hash keys to strings for NPZ format
        data_dict = {
            str(hash_id): embedding 
            for hash_id, embedding in self._cache[collection_name].items()
        }
        
        if not data_dict:
            # Don't save empty collections
            return
        
        collection_path = self._get_collection_path(collection_name)
        embeddings_file = self._get_embeddings_file(collection_name)
        metadata_file = self._get_metadata_file(collection_name)
        
        # Note: np.savez_compressed adds .npz automatically
        # We save without extension, NumPy adds .npz
        temp_embeddings_base = collection_path / "embeddings.tmp"
        temp_metadata_file = metadata_file.with_suffix('.json.tmp')
        
        try:
            # Ensure directory exists
            collection_path.mkdir(exist_ok=True, parents=True)
            
            # Save embeddings to temporary file first (atomic write)
            # Note: np.savez will add .npz automatically to the path
            # Using uncompressed format for speed (disk is cheap, time is not)
            np.savez(str(temp_embeddings_base), **data_dict)
            
            # The actual file created by NumPy is temp_embeddings_base + '.npz'
            actual_temp_file = Path(str(temp_embeddings_base) + '.npz')
            
            # Only after successful write, replace the old file using shutil (more robust)
            shutil.move(str(actual_temp_file), str(embeddings_file))
            
            # Save metadata
            metadata = {
                "collection_name": collection_name,
                "num_embeddings": len(self._cache[collection_name]),
                "embedding_dim": next(iter(self._cache[collection_name].values())).shape[0]
            }
            
            with open(str(temp_metadata_file), "w") as f:
                json.dump(metadata, f, indent=2)
            
            shutil.move(str(temp_metadata_file), str(metadata_file))
            
            self._dirty[collection_name] = False
            self._last_save_size[collection_name] = len(self._cache[collection_name])
            
            print(f"Saved {len(self._cache[collection_name])} embeddings to {collection_name}")
            
        except Exception as e:
            print(f"Error saving collection {collection_name}: {e}")
            # Clean up temp files if they exist
            try:
                # np.savez_compressed creates file with .npz extension added
                actual_temp_file = Path(str(temp_embeddings_base) + '.npz')
                if actual_temp_file.exists():
                    actual_temp_file.unlink()
                if temp_metadata_file.exists():
                    temp_metadata_file.unlink()
            except OSError:
                pass  # Ignore cleanup errors
            raise
    
    def create_collection(
        self, 
        collection_name: str, 
        vectors_config: Optional[Dict] = None
    ) -> None:
        """
        Create a new collection (mimics Qdrant interface).
        
        Args:
            collection_name: Name of the collection
            vectors_config: Vector configuration (ignored for local cache, kept for compatibility)
        """
        collection_path = self._get_collection_path(collection_name)
        collection_path.mkdir(exist_ok=True, parents=True)
        
        if collection_name not in self._cache:
            self._cache[collection_name] = {}
            self._dirty[collection_name] = True
            self._save_collection(collection_name)
    
    def get_collection(self, collection_name: str) -> Dict:
        """
        Get collection info (mimics Qdrant interface).
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Dictionary with collection info
            
        Raises:
            ValueError: If collection doesn't exist
        """
        metadata_file = self._get_metadata_file(collection_name)
        if not metadata_file.exists():
            raise ValueError(f"Collection '{collection_name}' does not exist")
        
        with open(metadata_file, "r") as f:
            return json.load(f)
    
    def retrieve(
        self, 
        collection_name: str, 
        ids: List[int], 
        with_vectors: bool = True
    ) -> List[Dict]:
        """
        Retrieve embeddings by IDs (mimics Qdrant interface).
        
        Args:
            collection_name: Name of the collection
            ids: List of hash IDs to retrieve
            with_vectors: Whether to include vectors in response
            
        Returns:
            List of dictionaries with 'id' and 'vector' keys
        """
        self._load_collection(collection_name)
        
        results = []
        cache = self._cache[collection_name]
        
        for hash_id in ids:
            if hash_id in cache:
                result = {"id": hash_id}
                if with_vectors:
                    result["vector"] = cache[hash_id]
                results.append(result)
        
        return results
    
    def upsert(
        self, 
        collection_name: str, 
        points: List[Dict]
    ) -> None:
        """
        Insert or update embeddings (mimics Qdrant interface).
        
        Args:
            collection_name: Name of the collection
            points: List of dictionaries with 'id' and 'vector' keys
        """
        self._load_collection(collection_name)
        
        for point in points:
            hash_id = point["id"]
            vector = np.array(point["vector"], dtype=np.float32)
            self._cache[collection_name][hash_id] = vector
        
        self._dirty[collection_name] = True
        
        # Auto-save every 1000 NEW embeddings since last save
        current_size = len(self._cache[collection_name])
        last_save_size = self._last_save_size.get(collection_name, 0)
        
        if current_size - last_save_size >= 1000:
            self._save_collection(collection_name)
    
    def scroll(
        self,
        collection_name: str,
        limit: int = 100,
        offset: Optional[int] = None,
        with_vectors: bool = True
    ) -> Tuple[List[Dict], Optional[int]]:
        """
        Scroll through collection (mimics Qdrant interface).
        
        Args:
            collection_name: Name of the collection
            limit: Maximum number of points to return
            offset: Offset for pagination (None for first batch)
            with_vectors: Whether to include vectors
            
        Returns:
            Tuple of (points list, next_offset)
        """
        self._load_collection(collection_name)
        
        cache = self._cache[collection_name]
        all_ids = sorted(cache.keys())
        
        start_idx = offset if offset is not None else 0
        end_idx = min(start_idx + limit, len(all_ids))
        
        points = []
        for i in range(start_idx, end_idx):
            hash_id = all_ids[i]
            point = {"id": hash_id}
            if with_vectors:
                point["vector"] = cache[hash_id]
            points.append(point)
        
        next_offset = end_idx if end_idx < len(all_ids) else None
        
        return points, next_offset
    
    def flush_all(self) -> None:
        """Save all dirty collections to disk."""
        for collection_name in list(self._cache.keys()):
            if self._dirty.get(collection_name, False):
                print(f"Flushing collection {collection_name} to disk...")
                self._save_collection(collection_name, force=True)
    
    def __del__(self):
        """Ensure all data is saved when object is destroyed."""
        try:
            self.flush_all()
        except Exception:
            pass  # Ignore errors during cleanup


class PointStruct:
    """Simple point structure to mimic Qdrant's PointStruct."""
    def __init__(self, id: int, vector: List[float]):
        self.id = id
        self.vector = vector

