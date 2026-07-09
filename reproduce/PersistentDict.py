import os
import ast

class PersistentDict(dict):
    """A dictionary backed by a folder where files are keys and parsed content are values."""
    
    def __init__(self, folder_path: str):
        """
        Initialize the MatrixDict with the given folder path.

        :param folder_path: The path to the folder to use as storage.
        """
        self.folder_path = folder_path
        os.makedirs(folder_path, exist_ok=True)
        for file in os.listdir(folder_path):
            file_path = self._get_file_path(file)
            assert(os.path.isfile(file_path))
            with open(file_path, 'r') as f:
                super().__setitem__(file, ast.literal_eval(f.read()))
    
    def _get_file_path(self, key: str) -> str:
        """
        Get the file path for a given key.

        :param key: The key to get the file path for.
        :return: The file path corresponding to the key.
        """
        return os.path.join(self.folder_path, key)
    
    def __setitem__(self, key: str, value) -> None:
        """
        Add a new key.

        :param key: The key to add.
        :param value: The value to associate with the key.
        """
        file_path = self._get_file_path(key)
        with open(file_path, 'w') as f:
            f.write(repr(value))
        super().__setitem__(key, value)

class MultilayerPersistentDict(dict):
    """A hierachy of PersistentDicts."""

    def __init__(self, base_folder: str, layers: int):
        """
        Initialize the MultilayerPersistentDict with the given base folder and number of layers.

        :param base_folder: The base folder to use as storage.
        :param layers: The number of layers in the hierarchy.
        """
        self.base_folder = base_folder
        self.layers = layers
        os.makedirs(base_folder, exist_ok=True)
        for folder in os.listdir(base_folder):
            folder_path = os.path.join(base_folder, folder)
            if os.path.isdir(folder_path):
                if self.layers > 1:
                    super().__setitem__(folder, MultilayerPersistentDict(folder_path, self.layers - 1))
                else:
                    super().__setitem__(folder, PersistentDict(folder_path))

    def __getitem__(self, key: str):
        """
        Get the MultilayerPersistentDict or PersistentDict for a given key.

        :param key: The key to get the Dict for.
        :return: The Dict corresponding to the key.
        """
        if key not in self:
            folder_path = os.path.join(self.base_folder, key)
            if self.layers > 1:
                super().__setitem__(key, MultilayerPersistentDict(folder_path, self.layers - 1))
            else:
                super().__setitem__(key, PersistentDict(folder_path))
        return super().__getitem__(key)
    
    def __setitem__(self, key: str, value) -> None:
        """
        DELETED: Children are created on demand; setting items is not supported.
        """
        raise NotImplementedError("Setting items is not supported in MultilayerPersistentDict.")