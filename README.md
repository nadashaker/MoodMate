# MoodMate: real-time emotion recognition for children's learning

MoodMate reads a child's facial expression from the webcam in real time and adapts what they watch.
When they look calm they get educational videos. When they look sad, angry or scared, it pops up videos that
help them cheer up, calm down or feel brave. A parent dashboard shows how the child felt during each video.

MoodMate was my graduation project, built by a team of five and graded A+. In the team, I compared CNN models
for facial emotion recognition (ResNet50, VGG and a regularised Xception) and improved the web app.
After graduation I continued developing the system: the deep-learning pipeline, the webcam adaptation and the
web app described below.

## Screenshots

These were taken from the running app. The emotions come from the real model reading my own recorded webcam
sessions, fed in as the camera.

**Learning time.** The normal feed of educational videos. The camera bubble (top right) shows the face being read and the emotion it sees.

![The learning feed with the camera bubble showing a neutral face](docs/screenshot_learning.png)

**Cheer-up time.** Sadness held for 2 seconds brings up a pop-up, and a section of cheer-up videos is slotted into the feed.

![A pop-up offering cheer-up videos after MoodMate detects sadness](docs/screenshot_cheer_up.png)

**Calm-down time.** Anger brings calm-down videos and a breathing bubble to follow.

![The calm-down section with the breathing bubble and a kids' yoga video](docs/screenshot_calm_down.png)

**Parent dashboard, live.** Who is watching right now, how they feel, and today's mood split.

![The parent dashboard showing the child watching now and feeling angry](docs/screenshot_parent_live.png)

**Parent dashboard, history.** Each session's mood timeline, the mood during each video, and why MoodMate suggested what it did.

![A session in the parent history: mood timeline, mood during the video watched, and the pop-ups](docs/screenshot_parent_history.png)

## Key work

### 1. Ensemble of VGG16, ResNet50 and Regularised Xception
- **Three ImageNet-pretrained CNNs fine-tuned on FER-2013** for 7 emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.
- **A training pipeline :**
  - The whole dataset is kept on the GPU, with batched GPU augmentation: affine transforms, brightness/contrast jitter and random erasing.
  - bf16 mixed precision and channels-last memory layout.
  - AdamW with warm-up and cosine decay, label smoothing, and dropout regularisation.
- **Soft-voting ensemble** with horizontal-flip test-time augmentation. The original face and its mirror image run through the network in one batched pass.
- **Ensemble analysis:**
  - Each model is evaluated on its own.
  - Every pair of models is measured for *diversity* (agreement, Cohen's kappa, Q-statistic, double-fault, oracle accuracy), to see whether the models make different mistakes.
  - Every 2–4 model ensemble is searched, with weights tuned on validation data only.

### 2. Data-leakage audit of FER-2013
- **Found duplicate photos across the official splits:** some test images also appear in the training set, either exactly or re-saved or brightened. That inflates the usual test scores.
- **Built a near-duplicate detector** (`data.leak_free_masks`) from correlation of normalised image thumbnails, with a threshold chosen by visually inspecting matched pairs.
- **All evaluation and model selection** run on the copy-free images only.

### 3. From a dataset to a real webcam
- **Face crops that match the training data:**
  - YuNet face detection.
  - Eye-landmark alignment, so tilted heads are levelled.
  - Crops framed with the *same eye position and spacing as FER-2013 faces*, measured by running the detector on the dataset itself.
- **Guided recording tool** (`moodmate.record`): the screen walks the user through each emotion and saves labelled frames, with no keyboard needed.
- **Webcam evaluation** (`moodmate.webcam_eval`): searches crop settings (framing, alignment, lighting correction) on real recordings.
- **Personal and multi-person fine-tuning:**
  - Fine-tunes on webcam faces mixed 50/50 with FER-2013 images, so the models adapt without forgetting what they learned.
  - Evaluated with **leave-one-person-out** testing, which measures how the system performs for someone it has never seen.

### 4. A web app for children, with parent and child accounts
- **A scrolling video feed** that adapts to the child's emotion within 2 seconds:

  | Emotion | What MoodMate does |
  |---|---|
  | Neutral | Learning time: science, animals, experiments (the normal feed) |
  | Sad | Cheer-up videos |
  | Angry | Calm-down videos plus a breathe-with-me animation |
  | Fear | Brave and relaxation videos plus the breathing animation |
  | Disgust | A fresh start with something fun |
  | Happy | Creative time: drawing lessons |
  | Surprise | Explore time: amazing facts and creatures |

- **Child-safe content:**
  - Videos come only from verified official children's channels (SciShow Kids, Nat Geo Kids, Sesame Street, Cosmic Kids Yoga, PBS Kids, Art for Kids Hub, Super Simple Songs).
  - They are loaded from YouTube's public feeds, with no API key needed.
  - They play inside the page in YouTube's privacy-enhanced player.
  - Videos that refuse to play inside other sites are detected and replaced automatically.
- **Accounts:**
  - A parent creates an account and adds children.
  - A child logs in by tapping their avatar and entering a 4-digit PIN.
  - Passwords and PINs are stored as salted hashes, and wrong attempts are slowed down.
- **Parent dashboard:**
  - Live status: watching now, current feeling, current video.
  - Per-session history: a mood timeline, the mood split, **how the child felt during each video**, and why MoodMate suggested what it did.
- **Privacy by design:**
  - Camera frames are processed in memory on the local machine and never saved.
  - Only emotion labels and timings are stored.

## Project structure

```
moodmate/
  data.py          FER-2013 loading, GPU augmentation, near-duplicate (leakage) detection
  models.py        VGG16, ResNet50, Regularised Xception (and ConvNeXt-Tiny for comparison) via timm
  train.py         training loop (mixed precision, warm-up + cosine schedule, best-epoch selection)
  analyze.py       single-model metrics, pairwise diversity, exhaustive ensemble search
  face.py          YuNet face detection, eye alignment, FER-2013-matched cropping
  infer.py         batched prediction with flip test-time augmentation
  predictor.py     frame -> face -> ensemble probabilities (used by the web app)
  live.py          desktop webcam demo
  record.py        guided recording of labelled webcam faces
  webcam_eval.py   accuracy on recorded faces and crop-setting search
  personalize.py   fine-tuning on one person's faces
  people.py        multi-person fine-tuning and leave-one-person-out evaluation
  webapp/          Flask web app: feed, accounts, parent dashboard, video library
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Put the FER-2013 parquet files (`train`, `publicTest`, `privateTest`) in `data/fer2013/`.
Trained weights are not included in the repository.

## Usage

```bash
# train and compare the models
python -m moodmate.train --model vgg16            # vgg16 | resnet50 | xception | convnext_tiny
python -m moodmate.analyze --latency              # metrics, diversity and ensembles -> reports/

# webcam
python -m moodmate.live                           # desktop demo (VGG16 + ResNet50 + Reg. Xception)
python -m moodmate.record --person sara           # record someone's labelled faces (with permission)
python -m moodmate.people eval                    # leave-one-person-out evaluation
python -m moodmate.people train                   # fine-tune on everyone recorded

# web app
python -m moodmate.webapp                         # then open http://127.0.0.1:5000
```

On Windows, `start_moodmate.bat` starts the web app and opens the browser.

## Notes

- The models recognise *facial expressions*, which do not always match what a child feels inside.
- Recordings, accounts and history stay in `data/` on the local machine and are never committed.
