[Bugfix] No "not a git repository" message on import
=====================================================

 * ``libertem_holo.base.convenience.reconstruct_stack`` now assigns 
    a phase unwrapped with skimage method in the ``Result`` output. 
    It previously return None in ``res.unwrapped_phase`` (:issue:`190`).
