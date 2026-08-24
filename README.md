# Sign Language Detector

Real-time American Sign Language fingerspelling recognition from a webcam. MediaPipe extracts hand landmarks, a Random Forest classifies them, and predictions are drawn over the live video feed — either in a native OpenCV window or in the browser via Streamlit + WebRTC.

Recognizes 15 signs: **A B C D F G H I K L O W Y 3 7**

Built as a Human-Computer Interaction course project at VIT.

---

## How it works

The core design decision is *not* to classify raw pixels. Instead, MediaPipe reduces each frame to 21 hand landmarks, and the classifier only ever sees those coordinates. This makes the model small, fast enough for real-time CPU inference, and largely indifferent to background, lighting, and skin tone.

```
webcam frame
    ↓  MediaPipe Hands
21 landmarks (x, y)
    ↓  translation normalization:  x - min(x),  y - min(y)
42-dim feature vector
    ↓  Random Forest
predicted sign
```

**Why subtract the minimum?** Raw landmark coordinates are absolute positions in the frame, so the same sign made in the top-left and bottom-right produces completely different vectors. Subtracting the per-frame minimum shifts every hand to a common origin, making the features translation-invariant. The model then learns hand *shape* rather than hand *location*.

Note that this normalizes position but not scale — a hand close to the camera still yields larger values than one far away. Dividing by the bounding-box size would add scale invariance, and is the most obvious next improvement.

## Pipeline

| Stage | Script | Output |
|---|---|---|
| 1. Collect | `collect_imgs.py` | 100 webcam images × 15 classes → `data/` |
| 2. Extract | `create_dataset.py` | Landmark features → `data.pickle` |
| 3. Train | `train_classifier.py` | Random Forest → `model.p` |
| 4a. Infer | `inference_classifier.py` | Live OpenCV window |
| 4b. Serve | `stream.py` | Browser app via Streamlit + WebRTC |

`model.p` is committed, so you can skip straight to stage 4.

## Quickstart

```bash
git clone https://github.com/Jefferson0511/sign-language-detector.git
cd sign-language-detector
pip install -r requirements.txt

# Browser demo
streamlit run stream.py

# or native window
python inference_classifier.py
```

Requires a webcam and Python 3.11. `scikit-learn` is version-pinned because `model.p` is a pickled estimator and loading it under a different minor version raises `InconsistentVersionWarning`.

### Training your own signs

`data/` is gitignored (~105MB of raw frames), so retrain from scratch to add or change signs:

```bash
python collect_imgs.py       # press Q to start capturing each class
python create_dataset.py
python train_classifier.py
```

Then update `labels_dict` in `inference_classifier.py` and `stream.py` to match your class indices.

## Results

5-fold cross-validated accuracy on the 1500-sample dataset is **100%** — and that number should not be taken at face value.

The 100 images per class are consecutive frames captured while holding a single static pose, so they are near-duplicates of each other. Random cross-validation splits them across folds, meaning the model is validated on frames nearly identical to ones it trained on. This is textbook data leakage and the score reflects it.

A trustworthy evaluation would need frames captured in separate sessions, ideally from different people, with splits grouped by session. Real-world accuracy on unseen hands is meaningfully lower, particularly for visually similar pairs such as M/N/S/T — which is part of why those signs are excluded from the current label set.

## Known limitations

- **Static signs only.** J and Z require motion; this classifies single frames, so they cannot be represented.
- **Single hand.** `max_num_hands=1` is enforced, since the classifier expects exactly 42 features.
- **Single signer.** All training data comes from one person, so generalization to other hands is untested.
- **No scale normalization.** Distance from the camera affects the feature vector.

## Credits

Based on [computervisioneng/sign-language-detector-python](https://github.com/computervisioneng/sign-language-detector-python) (MIT), which provided the original four-stage pipeline.

Changes in this fork:
- Added `stream.py`, a browser-based demo using Streamlit and WebRTC
- Expanded and relabeled the class set to 15 signs, including numerals 3 and 7
- Enforced `max_num_hands=1` across the pipeline, replacing a `data_aux[:42]` truncation that silently corrupted predictions when a second hand entered the frame
- Fixed the bounding box, which was drawn offset from the hand because both corners were padded in the same direction
- Pinned `requirements.txt` to the versions that actually produce and load `model.p`

## License

MIT — see [LICENSE](LICENSE).

## Author

**Jefferson David Kingston** — [Portfolio](https://jefferson-kingston-portfolio.vercel.app/) · [GitHub](https://github.com/Jefferson0511)
