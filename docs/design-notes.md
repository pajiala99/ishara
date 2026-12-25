# Design notes

Why Ishara is built the way it is, as short questions with direct answers. Every number comes from
[`artifacts/`](../artifacts); the full tables are in the [README](../README.md).

## The problem

**Why sign language?**
India's health ministry still quotes a WHO estimate of about
[63 million people with significant hearing loss](https://dghs.mohfw.gov.in/national-programme-for-prevention-and-control-of-deafness.php).
Most hearing people can't read a sign, so a deaf signer often needs a third person to be understood. A camera and a
laptop can help with a small part of that.

**Isn't this just gesture recognition?**
A sign is handshape, orientation, location, movement and facial expression together, and it unfolds over time. Two signs
can share a handshape and differ only in movement, so the model has to read a sequence, not a picture.

**Why Indian Sign Language, when American Sign Language has more data?**
It's a different language with its own signs, many of them two-handed, so a model trained on ASL doesn't carry over.

**Words or sentences?**
Words: one clip in, one word out. Reading continuous signing also needs the stream cut into signs and a language model on
top. That isn't built.

## The data

**Which datasets?**

| | Words | Clips used | Signers |
|---|---|---|---|
| [Indian Sign Language Video Dataset](https://www.kaggle.com/datasets/prasadshet/indian-sign-language-video-dataset) (Kaggle, MIT) | 61 | 1,210 takes, plus tilted copies for training | One |
| [INCLUDE](https://zenodo.org/records/4010759) (AI4Bharat) | 263 | 4,284 | Several |

Nine words are in both, so together they give 315 words and 5,494 clips.

**How is leakage prevented?**
The split is made per word with a fixed seed before any training, and saved as `artifacts/split_combined.json`. It's
grouped by take, because a take and its tilted copies are near-duplicates: 1,640 tilted copies are in the training set and
none in validation or test.

**What was wrong with the first dataset?**
Each word was recorded by one person in one session of about five minutes, so its 20 takes are near-copies. All ten models
score 96.7–100% on it, a Random Forest included, and that is how the problem showed up. The score says the pipeline works.
It can't say which model is better.

**What replaced that test?**
Harder conditions on the same clips (fewer takes, damaged inputs, augmentation on and off), a second dataset with several
signers, and a test on signers the model has never seen.

## The features

**Why keypoints instead of raw video?**

- **They need less data.** Five takes per word are enough for 95.6% on the 61-word set.
- **They drop clothing, lighting and background,** which is what a pixel model learns instead. The two pretrained video
  networks score 90.4% and 80.0% on the combined test, and 2.4% and 0.6% on new signers, where guessing gives 1.6%.
- **They are small.** A clip becomes a 64 × 478 table, about 120 KB.

**What does MediaPipe give?**
21 points per hand, which hand it is, and 33 points on the body, for every frame. Nine upper-body points are kept: nose,
shoulders, elbows, wrists and hips.

**What is in the feature vector?**

| Per frame | Numbers |
|---|---|
| Nine body points: x, y, visibility | 27 |
| Both hands, measured from the body: x, y | 84 |
| Both hands, measured from the wrist and scaled by hand size: x, y, z | 126 |
| Was each hand found? | 2 |
| **Total** | **239** |

The change since the previous frame is added, which makes 478, and every clip is resampled to 64 frames.

**What makes it work for a tall person far away and a short person close up?**
Every coordinate is measured from the midpoint of the shoulders and divided by the shoulder width, in every frame. The two
people give nearly the same numbers.

**Why are the hands in there twice?**
Where a hand is and what shape it makes are separate parts of a sign. Measuring from the body gives the place, and
measuring from the wrist gives the shape.

**Why add the change between frames, if the model could work it out?**
It could, but it would spend capacity doing it. Subtracting neighbouring frames costs nothing.

**Why resample to 64 frames instead of padding?**
A slow and a fast version of a sign are the same sign. Resampling removes the difference in tempo and gives every model
the same input size. Changing the speed of the test clips costs one clip of 182 (98.4% against 98.9%).

**What happens when a hand isn't found?**
Its numbers become zero and its flag becomes 0, so the model can tell "not there" from "at the origin".

**What is the aspect fix?**
MediaPipe gives x as a fraction of the frame's width and y as a fraction of its height. INCLUDE is filmed in 1920 × 1080
and the Kaggle clips are close to square, so INCLUDE's bodies came out squashed sideways. Measuring x in frame heights
fixed that, and accuracy on new signers rose for every model measured both ways (the BiLSTM from 15.7% to 31.3%).

## The model

**Why a Transformer?**
Ten models were trained on one split with one recipe. The rule is macro F1 on the combined test, models within one point
count as tied, and ties go to accuracy on new signers. The Transformer and the 1-D CNN tie (95.8% top-1 each, macro F1 95.1
and 95.4), and on new signers the Transformer is ahead, 41.0% against 28.9%. It takes 0.8 ms per clip on a CPU.

**What does the attention pooling do?**
Every clip has idle frames before and after the sign. A small layer scores each frame, and the clip becomes the weighted
average, so the frames that carry the sign count most.

**How is overfitting held down?**
Dropout 0.3, label smoothing 0.1, weight decay, gradient clipping and early stopping, with augmentation that only imitates
what a real camera does: small shifts, rotation, scale, noise and speed changes.

**Why keep an SVM and a Random Forest?**
As honest baselines on the same features. On 315 words they fall behind, at 66.9% and 85.4%. They only see the mean, spread,
minimum and maximum of each number over the clip, so most of the order of the movement is lost to them.

**Why is the old BiLSTM still here?**
It was the first model, trained on the 61 Kaggle words. The results on fewer takes, damaged inputs and augmentation were
measured with it, so the checkpoint stays, and every script accepts it with `--ckpt`.

## The results

**How many recordings does a new word need?**
On the 61-word set: 48.9% from one take per word, 73.6% from two and 95.6% from five. Chance is 1.6%.

**How much of that is luck?**
Three runs of the full training with different seeds gave 98.9%, 100% and 100%, so gaps under about one point mean nothing.

**What breaks it?**
Hiding one hand: accuracy falls to 25.8%. Many ISL signs use both hands, so the information is gone. Off-centre framing,
noise, rotation, scale and speed cost at most one clip of 182. Losing 30% of the frames costs about two points, and a
mirrored signer about three.

**Why did augmentation make it worse?**
Mirroring did. With two takes per word the model scores 83.2% without augmentation, 75.5% with all of it, and 86.0% with
everything except mirroring. The Kaggle signer always uses the same dominant hand, so mirrored clips show the model
something the test never contains. A bug made it look worse at first (the mirror swapped the hands but not the arms). With
the bug fixed it still costs 10.4 points. An augmentation helps only when it imitates something that really happens.

**Where are the remaining mistakes?**
Studied on the two-take model, because the full one makes too few to learn from. Typical mix-ups are *knife* read as
*turtle*, *cabbage* as *injury* and *onion* as *brinjal*.

**How well does it read someone new?**
Worse, and this is the number to watch. The same Transformer trained on the Kaggle signer alone gets 41.0% on INCLUDE's
signers (71.1% within its top five). The model that ships has learned from several signers; more signers in the training
data is the clearest way to improve it.

## Running it live

**Is it real-time?**
Yes. The live app reads the last three seconds and predicts five times a second. Finding the landmarks takes most of the
time. It goes by the clock, not by frames: on a computer that is half as fast, 64 frames would be twice as long.

**How does it avoid speaking nonsense between signs?**
The model always answers with some word, so it is asked only when a hand is in view and a wrist has moved. A word is
spoken only if the model is at least 60% sure, says the same word three times in a row, and hasn't just said it.

**Why is "still" never spoken?**
Its ten clips in the dataset show someone standing with the hands down. The model learned that well: before this was
handled, it said "still" in most rests between two signs.

**Does it need Python?**
No. [`web/isl.js`](../web/isl.js) computes the same features in the browser and runs the model through ONNX. On the 178
held-out Kaggle clips the browser and Python give the same word every time.

**How do you know the browser computes the same features?**
A check compares the two on 2,281 clips: all 69,780,352 values are identical, bit for bit. In Python, training and the live
app share one file, `features.py`.

## Limits

- Single words only, and only the 315 it knows.
- No facial expression, which carries part of the grammar in ISL.
- It fails where MediaPipe fails: hidden hands and very low light.
- Video of a person is personal data, so everything runs on the device.
- It's an aid. It doesn't replace an interpreter, least of all in a hospital, a court or a school, where a wrong word has
  a real cost.
