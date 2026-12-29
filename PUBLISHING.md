# Publishing the research prototype

Extract this archive and open its top-level directory as the repository root. Include the hidden .streamlit and .github folders. Both boosters, the two .isotonic.json files, SHA256SUMS and transform settings belong in models/. No dataset or credentials are needed to start the app.

1. Run the verification command in the README using Python 3.12. In a new, empty Git repository, stage this directory and inspect the staged file list with **git diff --cached --name-only**. The default ignore file keeps local data and generated outputs out of Git.
2. Publish only after checking the project attribution and any applicable upstream permissions in ACKNOWLEDGMENTS.md. Keep the dataset, per-row scores, individual reviews, private paperwork and virtual environment out of the repository.
3. For a Streamlit deployment, choose app.py at the repository root and Python 3.12. Use requirements.txt. The app uses local model files and no API keys. Do not submit real account details to a public deployment.
4. Run Cases A, B and C with both fits and test both PDF downloads. The CI configuration also runs the example and edge-case tests on Ubuntu and Windows. A workflow definition does not establish that a hosted run has succeeded.

The publication package deliberately contains only aggregate experimental results. The research scripts can rerun the experiments after the user obtains the benchmark separately. Archive-specific checks also require the five row-level exports from the private local edition.
