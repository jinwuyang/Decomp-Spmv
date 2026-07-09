import os
import glob

import ssgetpy

def fetch_matrices(dir : str) -> list[str]:
    """
    Download matrices from the SuiteSparse Matrix Collection into the given directory.
    
    :param dir: The directory to download matrices into
    :return: A list of file paths to the available matrix files
    """
    ss_matrices = ssgetpy.search(None, limit=-1)
    for problem in ss_matrices:
        group = problem.group
        name = problem.name

        target_dir = os.path.join(dir, group)

        # Fetch this single matrix into base_dir/group/name/
        ssgetpy.fetch(
            name,
            group=group,
            location=target_dir
        )

    return glob.glob(os.path.join(dir, "*", "*", "*.mtx"))
