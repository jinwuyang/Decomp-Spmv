import asyncio
from time import sleep

import os

import hashlib

from concurrent.futures import ProcessPoolExecutor
from rich.progress import Progress, BarColumn, DownloadColumn, TransferSpeedColumn, TimeElapsedColumn
from multiprocessing import Manager

CHUNK_SIZE = 2 ** 25
def compute_hash(mtx_file: str, progress_queue) -> tuple[str, str]:
    """
    Computes the SHA256 hash of a file, updating progress via a queue.
    
    :param mtx_file: Path to the matrix file
    :param progress_queue: Queue to report progress
    :return: Tuple of file path and its SHA256 hash
    """
    hash = hashlib.sha256()
    with open(mtx_file, "rb") as f:
        while True:
            data = f.read(CHUNK_SIZE)
            if not data:
                break
            hash.update(data)
            progress_queue.put(len(data))
    return mtx_file, hash.hexdigest()

def compute_hashes(files: list[str]) -> dict[str, str]:
    """
    Computes the SHA256 hashes of the given files in parallel.
    
    :param files: The files to hash
    :return: A dictionary mapping file paths to their SHA256 hashes
    """
    files_size = sum(os.path.getsize(f) for f in files)

    hashes = {}
    progress_queue = Manager().Queue()

    with Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeElapsedColumn()
    ) as progress:
        task = progress.add_task("Computing hashes...", total=files_size)

        with ProcessPoolExecutor() as executor:
            futures = [
                executor.submit(compute_hash, mtx_file, progress_queue)
                for mtx_file in sorted(files, key=lambda f: os.path.getsize(f), reverse=True)
            ]

            while progress.finished is False:
                while True:
                    try:
                        progress.update(task, advance=progress_queue.get(block=False))
                        progress_queue.task_done()
                    except:
                        break
                sleep(0.1)

            for future in futures:
                assert(future.done())
                mtx_file, hash = future.result()
                hashes[mtx_file] = hash
    return hashes
