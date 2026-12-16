# Smart Bin Challenge

*Mini-project of the course **Deep Learning for Image Analysis**, for Master's students at
PSL University, Dauphine Paris and Dauphine Tunis.*

Build an app that looks at a photo of waste and says what it is made of:
**cardboard, glass, metal, paper or plastic**. Train it, put it online, and climb the [class leaderboard](https://smart-bin-j11f.onrender.com).

You work in pairs, for one session of 3 hours.

```
 data/train ──> train.py ──> model.pt ──> app.py (your Streamlit app) ──> leaderboard
 500 images     you write     your        you design                      score and rank
                this          model
```

## 1. Get the code

One of you clicks **Use this template > Create a new repository** (choose **Private**) and invites the other in
*Settings > Collaborators*. Then, on your laptop:

```bash
git clone <the address of YOUR repository>
cd <its folder>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Write the missing parts

| File | What is in it | Your work |
|---|---|---|
| `model.py` | the network | `TO_DO 1` adapt it to 5 classes, `TO_DO 2` compute probabilities |
| `train.py` | the training | `TO_DO 3` training step, `TO_DO 4` accuracy, `TO_DO 5` data augmentation |
| `app.py` | your app | `TO_DO 6` and `TO_DO 7`: make it yours |
| `api.py` | the calls to the leaderboard | nothing, but read it |

```bash
python check.py             # are my TO_DOs correct?
python train.py             # trains and saves the best model in model.pt
streamlit run app.py        # opens your app
```

Start with `TO_DO 1` to `4` and a first simple model. **Get a first score on the leaderboard early**, then improve.

## 3. Keep your secrets secret

Your token is like a password: whoever has it can submit in your name. So it never goes in the code or on GitHub.

1. Copy `.env.example` and name the copy `.env`.
2. Fill in `TEAM_TOKEN` (given in class) and choose an `APP_PIN`. `API_URL` is already there.
3. Run `git status`: `.env` must **not** appear. The `.gitignore` file tells git to ignore it.

Pushed it by mistake? Deleting the file is not enough, because git keeps the history. Ask for a new token.

## 4. Submit

In your app, open the **Submit** tab: check your token, predict the test images, send. You have **10 submissions**.

The app writes the CSV file for you. If you create it yourself, follow `data/sample_submission.csv` (random answers):

```
id,prediction
000f24d99f,cardboard
004c0a15be,glass
005fdac7cd,glass
...
```

- The first line is exactly `id,prediction`, with a comma between the columns.
- One line per test image, 1,040 in total. The `id` is the file name without `.jpg`.
- The prediction is a class name in lower case: `cardboard`, `glass`, `metal`, `paper` or `plastic`.

Your app sends the predictions to the leaderboard's **API** and reads the answer, which starts with a status code:

| Code | Meaning |
|---|---|
| 200 | accepted: here is your score |
| 401 | wrong token |
| 403 | submissions are closed |
| 422 | something is wrong in the CSV: the message says what (no attempt used) |
| 429 | no attempts left |

The live score uses half of the test images. The other half decides the **final ranking**, using your best live submission.

## 5. Put your app online

1. Push your work, including `model.pt`:
   `git add .`, then `git status` (no `.env`?), `git commit -m "Our first model"`, `git push`.
2. On [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, create an app from your repository, main file `app.py`.
3. In the app's settings, open **Secrets** and write your three values, this time with quotes:
   ```toml
   API_URL = "https://smart-bin-j11f.onrender.com"
   TEAM_TOKEN = "SB-..."
   APP_PIN = "..."
   ```
4. Open your app on your phone and take a photo of something.

## 6. Make it better

Anything goes, as long as you start from one of these three models:

| `MODEL` | Good to know |
|---|---|
| `mobilenet_v3_small` | the fastest without a GPU: start here |
| `resnet18` | the one from the transfer learning lab |
| `efficientnet_b0` | often better, but slow to train on a CPU |

Some ideas: augmentation, dropout, a different head, more layers to train, a smaller learning rate for the old layers, more
epochs, averaging several predictions of the same image. Look at the photos your model gets wrong: what do they have in common?

Change one thing at a time and keep a table: it shows which ideas worked.

| What we changed | Validation accuracy | What we think |
|---|---|---|
| first model | | |

## Evaluation

Your grade for this mini-project takes into account:

1. **Your final score** on the leaderboard.
2. **Your Streamlit app**, online and working.
3. **Your ideas.** Be creative: change the hyperparameters, the model's layers, the way you prepare and augment the training
   images, or add features to your app. Every smart idea counts, so explain yours in the **About** tab of your app.

## Rules

1. Only the three models above, with their ImageNet weights.
2. Train only on `data/train`: no other images, and no labelling of the test images by hand.
3. Your code must reproduce your predictions: you may be asked to run it again.

## Data

`data/train` has 100 images per class. `data/test` has 1,040 images without labels. All are 256 × 256, taken in very different places.
`data/sample_submission.csv` shows the expected format. Image credits: [CREDITS.md](CREDITS.md).
