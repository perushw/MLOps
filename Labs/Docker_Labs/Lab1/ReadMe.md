## My Changes from the Original Lab

I tested this on Windows with Docker 29.5.3 using the PowerShell commands below.

### Dataset
- I replaced iris with the [UCI Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) dataset (`src/data/dry_bean.csv`). It's 13,611 beans from 7 types (Barbunya, Bombay, Cali, Dermason, Horoz, Seker and Sira) with 16 features measured from pictures of the beans, like area, perimeter and roundness.
- I made the csv from the excel file on the UCI site. There were 68 duplicate rows so I dropped them, which leaves 13,543. I also rounded the numbers to 6 decimals, which cut the file size about in half.
- The csv is in `src/` so it gets copied into the image along with the code.
- Some types have a lot more beans than others (3,546 Dermason vs 522 Bombay), so I stratified the train/test split.

### main.py
- It prints the test accuracy and a classification report now. Before it just printed "The model training was successful" so you couldn't see how the model did. Accuracy is 0.916. Sira was the hardest type (F1 0.85) and Bombay was the easiest (F1 1.00).
- The original saved `iris_model.pkl` inside the container, so the model file never ended up on my computer, and a new container doesn't have it either. Now it saves to a `model/` folder that I mount from my computer with `-v`, so `model/dry_bean_model.pkl` is still there after the container stops.
- Added `n_jobs=-1` so training uses all the CPU cores.
- Put the data loading and the split in a `load_split()` function so `predict.py` can reuse it.

### predict.py
- New file. It loads the model from the mounted `model/` folder and predicts one bean of each type from the test set. It got all 7 right.
- I mostly added it to try out two things. One is that a second container can use the model the first one saved, since they mount the same folder. The other is running a different command than the `CMD` in the dockerfile by adding it to the end of `docker run`.
- If the model folder isn't mounted it prints a short message telling you to run `main.py` first.

### dockerfile
- Switched `python:3.10` to `python:3.12-slim`. The image went from 2.07 GB to 660 MB in `docker image ls`.
- Moved copying `requirements.txt` and the `pip install` above copying the code. Before, changing anything in `main.py` made it reinstall everything (about 50 seconds for me). Now it uses the cached layer.
- Added `--no-cache-dir` to `pip install` so pip's cache doesn't end up in the image.
- Cut the comments down to the ones that are actually needed.

### Other changes
- Pinned the versions in `requirements.txt` (`scikit-learn==1.9.1`, `pandas==3.1.2`, `joblib==1.6.0`) and added pandas for reading the csv.
- Added a `.dockerignore` so `__pycache__` and `src/model` (which gets created if you run `main.py` without Docker) don't get copied into the image.
- Added a `.gitignore` for `model/` and `.tar` files. The tar from `docker save` is 144 MB, which is over GitHub's file size limit anyway.
- I use `docker save -o my_image.tar lab1:v1` instead of `docker save lab1:v1 > my_image.tar`. When I ran the `>` version in Windows PowerShell the tar file was broken and `docker load` gave an "invalid tar header" error.
- Added `--rm` to `docker run` so old containers get cleaned up.

### Running the Lab Locally
Docker needs to be running. Run everything from the `Lab1` folder. The commands are the same on every OS except the ones with `-v`. On Windows use PowerShell for those, since the `$(pwd)` version mounted the wrong folder when I tried it in Git Bash.

#### 1. Build the image
```bash
docker build -t lab1:v1 .
```

#### 2. Train the model
This runs `main.py` and saves the model to `model/dry_bean_model.pkl`.

Mac or Linux:
```bash
docker run --rm -v "$(pwd)/model:/app/model" lab1:v1
```

Windows PowerShell:
```powershell
docker run --rm -v "${PWD}/model:/app/model" lab1:v1
```

#### 3. Make predictions
Same as step 2 but with `python predict.py` added at the end, so it runs that instead of `main.py`.

Mac or Linux:
```bash
docker run --rm -v "$(pwd)/model:/app/model" lab1:v1 python predict.py
```

Windows PowerShell:
```powershell
docker run --rm -v "${PWD}/model:/app/model" lab1:v1 python predict.py
```

#### 4. Save the image to a file and load it back
```bash
docker save -o my_image.tar lab1:v1
docker load -i my_image.tar
```

## Original Lab Commands

docker build -t lab1:v1 .

docker save lab1:v1 > my_image.tar

docker run lab1:v1
