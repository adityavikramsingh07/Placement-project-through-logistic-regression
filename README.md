# Placement Prediction with Logistic Regression

Predicts if a student gets a campus placement from their CGPA and IQ. It is a small, complete machine learning project: data, model, fair testing, chart and web page.

![Tests](https://github.com/adityavikramsingh07/Placement-project-through-logistic-regression/actions/workflows/tests.yml/badge.svg)

![Decision boundary: the colour changes with CGPA and hardly at all with IQ](docs/decision_boundary.png)

## What I found

| Inputs | Accuracy |
|---|---|
| CGPA and IQ | 90.2% ± 9.0% |
| CGPA only | **90.7% ± 9.2%** |
| IQ only | 47.1% ± 15.8% |

**IQ does not help at all in this data.** On its own it is no better than tossing a coin, because half of the students were placed. That is why the colours in the chart change from left to right, but not from bottom to top.

**One test is not enough.** My first version tested on only 10 students and got 90%. With so few students, one wrong answer changes the score by 10%. These numbers are the average of 200 tests (10 folds, repeated 20 times), and they show the spread too.

## Run it

```bash
git clone https://github.com/adityavikramsingh07/Placement-project-through-logistic-regression.git
cd Placement-project-through-logistic-regression
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py             # web page with two sliders
python evaluate.py               # print the table, draw the chart
pytest                           # tests
```

You need Python 3.11 or newer.

![Web page with sliders for CGPA and IQ](docs/app.png)

## How it works

1. Scale CGPA and IQ to the same range, so the bigger IQ numbers do not dominate.
2. Fit logistic regression, which gives a chance between 0% and 100%.
3. Keep the scaling inside the model pipeline, so the test students never influence the training.

```
model.py      data, model and accuracy
evaluate.py   prints the results and draws the chart
app.py        Streamlit page
data/         100 students
notebooks/    my first version, step by step
tests/        checks the data and the findings above
```

## Limits

There are only 100 students and two inputs. It is good for learning, but not for real decisions about students. Skills, projects and interviews matter and are not in the data.
