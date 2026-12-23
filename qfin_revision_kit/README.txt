QFin revision kit (runs from its own folder, e.g. Downloads)
=============================================================
1. Edit config.py: paste the full path of your QFin project folder.
2. Edit hooks.py: fill each function by calling your existing QFin code
   (import your modules under the comment near the top).
3. Put input files in inputs/ (see Experiments_and_Inputs_Guide.docx, Section 1).
4. Open a terminal in this folder and run:  python check_setup.py
5. Run the experiments one at a time, e.g.  python exp_t3_compute_matched.py
6. Zip the results/ folder and send it back.
Requirements: numpy, pandas, scipy, scikit-learn, plus your QFin environment.
