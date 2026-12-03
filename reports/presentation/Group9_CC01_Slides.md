---
marp: true
theme: default
size: 16:9
paginate: true
header: ""
footer: '<div class="f-left">Dương Đăng Khoa (HCMUT)</div><div class="f-mid">Vehicle Loan Default Prediction</div><div class="f-right">November 2026</div>'
style: |
  /* ==========================================================================
     HCMUT Beamer Template — Clean & Simple 18-Slide Presentation Edition
     Faithful to template_slide.pdf (16:9 Widescreen 1280x720)
     ========================================================================== */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

  :root {
    --hcmut-header: #1A4876;
    --hcmut-dark: #061A33;
    --hcmut-mid: #113257;
    --hcmut-light: #1D4E80;
    --hcmut-cyan: #0082D6;
    --hcmut-soft: #EEF4FA;
    --hcmut-border: #C7D8E8;
    --text-main: #14263C;
    --text-muted: #52657A;
    --green: #1B7A4E;
    --green-bg: #E8F6EE;
    --amber: #B86E00;
    --amber-bg: #FFF6E3;
    --red: #C0392B;
    --red-bg: #FDECEC;
  }

  section {
    font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
    color: var(--text-main);
    background-color: #FFFFFF;
    background-image: url('./assets/bg_content.jpg');
    background-size: 100% 100%;
    background-repeat: no-repeat;
    padding: 96px 88px 52px 88px;
    font-size: 20px;
    line-height: 1.45;
    display: flex;
    flex-direction: column;
    justify-content: center;
    box-sizing: border-box;
  }

  /* Full-width HCMUT Navy Header Bar */
  section > h1 {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 74px;
    margin: 0;
    padding: 0 38px;
    background: var(--hcmut-header);
    color: #FFFFFF;
    font-size: 31px;
    font-weight: 700;
    letter-spacing: -0.01em;
    display: flex;
    align-items: center;
    box-shadow: 0 2px 6px rgba(6, 26, 51, 0.22);
    z-index: 15;
  }

  /* 3-Part Navy Footer Bar */
  footer {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 30px;
    padding: 0;
    margin: 0;
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    align-items: stretch;
    font-size: 13px;
    font-weight: 700;
    color: #FFFFFF;
    z-index: 15;
  }
  footer .f-left  { background: var(--hcmut-dark);  display: flex; align-items: center; justify-content: center; }
  footer .f-mid   { background: var(--hcmut-mid);   display: flex; align-items: center; justify-content: center; }
  footer .f-right { background: var(--hcmut-light); display: flex; align-items: center; justify-content: center; padding-right: 54px; }

  section::after {
    position: absolute;
    right: 14px;
    bottom: 0;
    height: 30px;
    line-height: 30px;
    font-size: 13px;
    font-weight: 700;
    color: #FFFFFF;
    content: attr(data-marpit-pagination) ' / ' attr(data-marpit-pagination-total);
    z-index: 20;
  }

  p { margin: 0 0 8px 0; }
  ul { margin: 6px 0 0 0; padding-left: 22px; }
  li { margin-bottom: 8px; }
  code {
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 0.85em;
    background: #EEF4FA;
    color: #0D3562;
    padding: 1px 6px;
    border-radius: 4px;
  }
  strong { color: var(--hcmut-dark); }

  /* Simple Clean Tables */
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 19px;
    background: rgba(255, 255, 255, 0.97);
    margin: 6px 0;
    border-top: 2.5px solid var(--hcmut-header);
    border-bottom: 2.5px solid var(--hcmut-header);
  }
  table th {
    background: #E8F0F8;
    color: var(--hcmut-dark);
    font-weight: 700;
    padding: 11px 16px;
    border-bottom: 1.5px solid var(--hcmut-header);
    text-align: left;
  }
  table td {
    padding: 11px 16px;
    border-bottom: 1px solid #DCE6F0;
    vertical-align: middle;
  }
  table tr.warn-row td {
    background: #FDECEC;
    color: #8E1B12;
  }

  /* Grid Helpers */
  .cols-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items: stretch; }
  .cols-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; align-items: stretch; }

  /* Large Clean KPI Cards */
  .kpi-card {
    background: rgba(255, 255, 255, 0.97);
    border: 1.5px solid var(--hcmut-border);
    border-top: 5px solid var(--hcmut-header);
    border-radius: 10px;
    padding: 26px 18px;
    text-align: center;
    box-shadow: 0 3px 10px rgba(10, 38, 71, 0.06);
  }
  .kpi-card.cyan { border-top-color: var(--hcmut-cyan); }
  .kpi-card.red  { border-top-color: var(--red); }
  .kpi-val { font-size: 46px; font-weight: 800; color: var(--hcmut-header); line-height: 1.1; }
  .kpi-card.cyan .kpi-val { color: var(--hcmut-cyan); }
  .kpi-card.red  .kpi-val { color: var(--red); }
  .kpi-lbl { font-size: 17px; font-weight: 600; color: var(--text-muted); margin-top: 10px; }

  /* Simple Content Cards */
  .card {
    background: rgba(255, 255, 255, 0.97);
    border: 1.5px solid var(--hcmut-border);
    border-radius: 10px;
    padding: 20px 22px;
    box-shadow: 0 2px 8px rgba(10, 38, 71, 0.05);
  }
  .card-title {
    font-size: 19.5px;
    font-weight: 700;
    color: var(--hcmut-header);
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .card-sub {
    font-size: 17.5px;
    color: var(--text-main);
    line-height: 1.45;
  }

  /* Single-Line Bottom Takeaway */
  .callout {
    background: var(--hcmut-soft);
    border-left: 5px solid var(--hcmut-header);
    border-radius: 0 6px 6px 0;
    padding: 12px 20px;
    margin-top: 16px;
    font-size: 18.5px;
    font-weight: 500;
    color: var(--text-main);
  }
  .callout.green { background: var(--green-bg); border-left-color: var(--green); }
  .callout.red   { background: var(--red-bg);   border-left-color: var(--red); }
  .callout.amber { background: var(--amber-bg); border-left-color: var(--amber); }

  /* Clean Chart Container */
  .fig-wrap {
    background: rgba(255, 255, 255, 0.98);
    border: 1px solid #DCE6F0;
    border-radius: 8px;
    padding: 10px;
    text-align: center;
  }
  .fig-wrap img {
    display: block;
    margin: 0 auto;
    max-width: 100%;
    object-fit: contain;
  }

  /* Beamer 3D Sphere Badges */
  .badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: radial-gradient(circle at 32% 30%, #4E86BC 0%, #1A4876 55%, #071E38 100%);
    color: #FFFFFF;
    font-size: 16px;
    font-weight: 700;
    box-shadow: 0 2px 4px rgba(6, 26, 51, 0.35);
    flex-shrink: 0;
  }
  .badge-sm { width: 26px; height: 26px; font-size: 14px; }

  /* Title Slide */
  section.title {
    background-image: url('./assets/bg_title.jpg');
    background-size: 100% 100%;
    padding: 28px 140px 24px 140px;
    align-items: center;
    justify-content: space-between;
    text-align: center;
  }
  section.title footer, section.title::after { display: none; }
  .title-logos { display: flex; align-items: center; justify-content: center; gap: 28px; margin-top: 6px; }
  .title-logos img { height: 74px; object-fit: contain; }
  .title-course { font-size: 20px; font-weight: 700; color: var(--hcmut-cyan); letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 8px; }
  .title-main { font-size: 42px; font-weight: 800; color: var(--hcmut-header); line-height: 1.18; margin: 0 0 8px 0; }
  .title-sub { font-size: 24px; font-weight: 600; color: var(--hcmut-mid); }
  .title-meta { font-size: 20px; line-height: 1.55; color: #111827; }
  .title-org { font-size: 17.5px; line-height: 1.45; color: #26384E; }
  .title-date { font-size: 20px; font-weight: 600; color: #111827; }
  .title-banner img { height: 38px; object-fit: contain; }

  /* Agenda / TOC Slide */
  section.toc { padding: 110px 110px 60px 210px; justify-content: center; }
  .toc-list { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 26px; }
  .toc-item { display: flex; align-items: center; gap: 20px; font-size: 27px; font-weight: 700; color: var(--hcmut-header); }
  .toc-item .badge { width: 38px; height: 38px; font-size: 19px; }

  /* End Slide */
  section.end {
    background-image: url('./assets/bg_content.jpg');
    background-size: 100% 100%;
    padding: 60px 140px;
    align-items: center;
    justify-content: center;
    text-align: center;
  }
  section.end footer, section.end::after { display: none; }
  .end-title { font-size: 58px; font-weight: 700; letter-spacing: 0.14em; color: #111827; margin-bottom: 10px; }
  .end-sub { font-size: 28px; font-style: italic; color: var(--hcmut-header); margin-bottom: 36px; }
  .end-block { font-size: 19px; line-height: 1.6; color: #1F2937; margin-bottom: 18px; }
  .end-label { font-weight: 700; color: var(--hcmut-header); }
---

<!-- _class: title -->
<!-- _paginate: false -->

<div class="title-logos">
  <img src="./assets/logo_vnuhcm.png" alt="VNU-HCM Logo" />
  <img src="./assets/logo_hcmut.png" alt="HCMUT Logo" />
</div>

<div>
  <div class="title-course">Course Project &mdash; CO3135 Programming for AI &amp; Data Science</div>
  <div class="title-main">Vehicle Loan Default Prediction</div>
  <div class="title-sub">An Empirical Machine Learning Study</div>
</div>

<div class="title-meta">
  <strong>Lecturer:</strong> Trần Huy<br/>
  <strong>Student:</strong> Dương Đăng Khoa &mdash; 2352551 &nbsp;(Group 9, Class CC01)
</div>

<div class="title-org">
  Faculty of Computer Science and Engineering<br/>
  Ho Chi Minh City University of Technology<br/>
  Vietnam National University Ho Chi Minh City
</div>

<div class="title-date">November 2026</div>

<div class="title-banner">
  <img src="./assets/banner_vnuhcm_hcmut.png" alt="VNU-HCM HCMUT" />
</div>

<!--
[Time: 0:00 - 0:30 | 30s]
Good afternoon Lecturer Trần Huy and everyone. I am Dương Đăng Khoa from Group 9, Class CC01.
Today I present our CO3135 project: predicting First Payment Default on 233,154 real-world vehicle loan contracts from L&T Financial Services.
-->

---

<!-- _class: toc -->

# Table of Contents

<ul class="toc-list">
  <li class="toc-item"><span class="badge">1</span> Motivation &amp; Research Questions</li>
  <li class="toc-item"><span class="badge">2</span> Dataset Audit &amp; Key Patterns</li>
  <li class="toc-item"><span class="badge">3</span> Related Work &amp; Gaps</li>
  <li class="toc-item"><span class="badge">4</span> Leakage-Free Methodology</li>
  <li class="toc-item"><span class="badge">5</span> Experimental Results &amp; Policy</li>
  <li class="toc-item"><span class="badge">6</span> Conclusions &amp; Next Steps</li>
</ul>

<!--
[Time: 0:30 - 1:00 | 30s]
Our 15-minute talk walks through six clear steps:
why vehicle loan default matters, what we discovered in the data, gaps in prior work, our leakage-free pipeline, six key experimental results with a practical underwriting policy, and final takeaways.
-->

---

# Why This Problem Matters

<div class="cols-3" style="margin-bottom: 18px;">
  <div class="kpi-card">
    <div class="kpi-val">233,154</div>
    <div class="kpi-lbl">Real Vehicle Loans<br/>(Aug&ndash;Oct 2018)</div>
  </div>
  <div class="kpi-card cyan">
    <div class="kpi-val">55.66%</div>
    <div class="kpi-lbl">No Credit Score<br/>(Thin-File Borrowers)</div>
  </div>
  <div class="kpi-card red">
    <div class="kpi-val">21.71%</div>
    <div class="kpi-lbl">First Payment Default<br/>(3.61 : 1 Imbalance)</div>
  </div>
</div>

<div class="callout">
  <strong>Goal:</strong> Predict whether a borrower will miss their <strong>very first installment</strong> before loan approval &mdash; despite thin credit files, high default loss (50% LGD), and seasonal risk shifts.
</div>

<!--
[Time: 1:00 - 1:55 | 55s]
In emerging-market vehicle financing, over one in five borrowers (21.71%) miss their very first monthly payment — known as First Payment Default.
Predicting this before disbursal is challenging for three reasons: more than half of applicants (55.66%) have no numeric credit score at all; missing a default loses roughly 50% of loan principal vs only 10% net margin on a good loan; and default rates surge unpredictably across festive weeks.
-->

---

# Four Questions We Answer

<div class="cols-2" style="gap: 22px;">
  <div class="card" style="border-top: 4px solid var(--hcmut-header);">
    <div class="card-title"><span class="badge badge-sm">1</span> Which Model Wins?</div>
    <div class="card-sub">Do boosted trees (<code>LightGBM</code>, <code>XGBoost</code>) beat linear, bagging, and neural models on future loans?</div>
  </div>

  <div class="card" style="border-top: 4px solid var(--hcmut-cyan);">
    <div class="card-title"><span class="badge badge-sm">2</span> Which Features Matter?</div>
    <div class="card-sub">How much lift comes from financial ratios vs. dealer, branch, and region history?</div>
  </div>

  <div class="card" style="border-top: 4px solid var(--red);">
    <div class="card-title"><span class="badge badge-sm">3</span> Does Random Splitting Lie?</div>
    <div class="card-sub">How much does standard 80/20 random splitting overstate real future performance?</div>
  </div>

  <div class="card" style="border-top: 4px solid var(--green);">
    <div class="card-title"><span class="badge badge-sm">4</span> SMOTE or Threshold Tuning?</div>
    <div class="card-sub">Should we oversample defaults or keep natural priors and optimize the approval cutoff?</div>
  </div>
</div>

<!--
[Time: 1:55 - 2:45 | 50s]
Rather than just fitting a single model, we answer four practical questions for real credit teams:
1. Which model family generalizes best to unseen future loans?
2. Where does predictive accuracy actually come from — domain ratios or dealer/region signals?
3. How severely does random 80/20 splitting mislead us compared to time-based testing?
4. Should we apply SMOTE oversampling, or keep natural class priors and tune the cost threshold?
-->

---

# Data Audit: Fixing Issues Before Modeling

<table>
  <thead>
    <tr>
      <th style="width:45%;">What We Found (233,154 rows)</th>
      <th style="width:55%;">Cleaning Action</th>
    </tr>
  </thead>
  <tbody>
    <tr class="warn-row">
      <td><code>UniqueID</code> increases with date (<i>&rho;</i> = 0.9998)</td>
      <td><strong>Drop</strong> (+ constant <code>MobileNo_Avl_Flag</code>) &mdash; prevents time leakage</td>
    </tr>
    <tr>
      <td>19,866 birth years parsed as <code>20xx</code> (8.5%)</td>
      <td><strong>Fix century</strong> &mdash; restores valid ages 18&ndash;69</td>
    </tr>
    <tr>
      <td>Missing <code>Employment.Type</code> (3.3%)</td>
      <td><strong>Keep as <code>"MISSING"</code></strong> &mdash; distinct risk signal (<i>p</i> &lt; 10<sup>&minus;41</sup>)</td>
    </tr>
    <tr>
      <td>55.7% carry special codes (&lt;300), not scores</td>
      <td><strong>Split regimes</strong> &mdash; separate codes from 300&ndash;890</td>
    </tr>
  </tbody>
</table>

<div class="callout green">
  Automated audit verified <strong>0 duplicate contracts</strong> and strictly pre-disbursal inputs only.
</div>

<!--
[Time: 2:45 - 3:40 | 55s]
Before training any model, we ran an automated audit across all 233,154 rows and 41 columns.
We caught four critical issues: UniqueID tracks DisbursalDate almost perfectly (rho = 0.9998) and must be dropped along with the constant MobileNo_Avl_Flag; 19,866 birth dates had a 2-digit century rollover bug; missing employment is informative across states so we keep it explicitly; and credit bureau codes below 300 must be separated from continuous numeric scores.
-->

---

# Two Key Patterns in the Data

<div class="fig-wrap">
  <img src="./assets/simple_01_data_patterns.png" style="max-height: 420px;" alt="Monthly temporal drift and credit bureau risk regimes" />
</div>

<div class="callout red">
  Default rates jump <strong>+5.0 pp</strong> in late October, and no-history borrowers (Code 0: <strong>22.2%</strong>) sit above the 20.6% Dev mean.
</div>

<!--
[Time: 3:40 - 4:40 | 60s]
Two patterns shape our entire modeling strategy.
On the left, default rates fluctuate across months and jump nearly 5 percentage points during late October's festival wave — from 20.6% in Development to 25.6% in the final week (peaking at 29.7% on October 31).
On the right, credit bureau risk spans from 12.0% in top Grade B up to 29.5% in Grade M, while no-history borrowers (Code 0, ~50% of Dev) sit above average at 22.2%.
-->

---

# Related Work & What Prior Studies Missed

<div class="cols-3" style="margin-bottom: 8px;">
  <div class="card" style="border-top: 4px solid var(--hcmut-header);">
    <div class="card-title"><span class="badge badge-sm">1</span> Model Family</div>
    <div class="card-sub">
      <strong>Literature:</strong> GBDTs beat linear &amp; neural models on tabular credit data <em>(Lessmann '15; Grinsztajn '22)</em>.<br/><br/>
      <strong>Here:</strong> Fair 6-model OOT benchmark.
    </div>
  </div>

  <div class="card" style="border-top: 4px solid var(--red);">
    <div class="card-title"><span class="badge badge-sm">2</span> LTFS Leakage Trap</div>
    <div class="card-sub">
      <strong>Literature:</strong> Wu (2025) reported <code>0.89</code> AUC on LTFS using random splits &amp; SMOTE.<br/><br/>
      <strong>Here:</strong> Strict time-based test + leak-free encoding.
    </div>
  </div>

  <div class="card" style="border-top: 4px solid var(--green);">
    <div class="card-title"><span class="badge badge-sm">3</span> Resampling Myth</div>
    <div class="card-sub">
      <strong>Literature:</strong> SMOTE ruins risk probabilities without lifting AUC <em>(Goorbergh '22; Elkan '01)</em>.<br/><br/>
      <strong>Here:</strong> Natural priors + Bayes cost cutoff + TreeSHAP.
    </div>
  </div>
</div>

<div class="callout amber">
  <strong>Gap Addressed:</strong> We evaluate ranking, probability calibration, and dollar loss strictly on future contracts.
</div>

<!--
[Time: 4:40 - 5:30 | 50s]
Three findings from the literature directly shape our design.
First, major benchmarks show gradient-boosted trees consistently outperform neural networks on structured credit tables.
Second, a recent 2025 LTFS paper reported 0.89 AUC using random splits and SMOTE without fold isolation or calibration checks — motivating our strict Out-of-Time design.
Third, van den Goorbergh (2022) proved SMOTE distorts probability calibration, favoring natural class priors paired with Bayes cost thresholds and TreeSHAP auditing.
-->

---

# Our Leakage-Free Pipeline

<div class="fig-wrap">
  <img src="./assets/simple_02_pipeline.png" style="max-height: 410px;" alt="5-step leakage-free pipeline and Out-of-Time split timeline" />
</div>

<div class="callout">
  Every preprocessing step, hyperparameter, and threshold is learned on <strong>past loans only</strong> &mdash; tested once on future loans.
</div>

<!--
[Time: 5:30 - 6:30 | 60s]
Our end-to-end pipeline runs deterministically (seed = 42) in five clean stages: Clean, Split, Features, Train, and Decide.
Crucially, we split strictly by date at October 23: zero days are shared between the 182,501 past Development contracts and the 50,653 Locked Future Test contracts. We also keep a parallel Random 80/20 split purely as a control experiment to measure validation bias.
-->

---

# Feature Engineering & Models Compared

<div class="cols-2">
  <div class="card" style="border-top: 4px solid var(--hcmut-cyan);">
    <div class="card-title"><span class="badge badge-sm">F</span> 3 Progressive Feature Tiers</div>
    <ul style="font-size: 18px;">
      <li><strong>F0 (Clean Raw):</strong> 84 cleaned features, parsed ages &amp; history.</li>
      <li><strong>F1 (+29 Domain):</strong> Split bureau &lt;300 vs. &ge;300, LTV ratios, delinquency &amp; anomaly flags.</li>
      <li><strong>F2_safe (+Channels):</strong> Safe out-of-fold risk averages for <code>branch</code>, <code>dealer</code> &amp; <code>pincode</code> (smoothed for rare IDs).</li>
    </ul>
  </div>

  <div class="card" style="border-top: 4px solid var(--hcmut-header);">
    <div class="card-title"><span class="badge badge-sm">M</span> 6 Models Across 4 Paradigms</div>
    <ul style="font-size: 18px;">
      <li><strong>Linear &amp; Tree:</strong> <code>LogisticRegression</code>, <code>DecisionTree</code>.</li>
      <li><strong>Bagging:</strong> <code>RandomForest</code> (150 trees).</li>
      <li><strong>Boosted Trees:</strong> <code>LightGBM</code> &amp; <code>XGBoost</code> (tuned via Optuna 5-fold CV).</li>
      <li><strong>Deep Learning:</strong> Tabular <code>MLP (128, 64)</code> with log-scaled inputs.</li>
    </ul>
  </div>
</div>

<div class="callout">
  <strong>Anti-Leakage Design:</strong> Channel risk encodings are computed strictly inside each training fold; unseen test dealers safely fall back to the training average.
</div>

<!--
[Time: 6:30 - 7:30 | 60s]
On the left, we test three nested feature tiers so we can measure exactly what helps: clean raw features (F0), +29 domain financial ratios (F1), and safe out-of-fold Empirical-Bayes target encoding for branch, dealer, and pincode (F2_safe, smoothing m=50). We also tested adding officer ID (Employee_code_ID) but kept it out of production due to staff-turnover risk.
On the right, we compare six models under identical 5-fold Development CV, using log-scaling for linear/neural models while preserving natural scales for trees.
-->

---

# Result 1: Boosted Trees Lead on Future Loans

<div class="fig-wrap">
  <img src="./assets/simple_03_model_benchmark.png" style="max-height: 415px;" alt="6-model Locked OOT ROC-AUC ranking" />
</div>

<div class="callout green">
  <strong>LightGBM (0.6621)</strong> and <strong>XGBoost (0.6620)</strong> lead all models; <code>MLP</code> (0.6525) ties <code>Logistic Regression</code> at 4.4&times; slower fit.
</div>

<!--
[Time: 7:30 - 8:30 | 60s]
Answering Question 1 on all 50,653 unseen future contracts:
Tuned LightGBM (0.6621 ROC-AUC, 0.3910 PR-AUC — a 1.53x lift over the 25.6% base rate) and XGBoost (0.6620) virtually tie at the top, clearly outperforming Random Forest (0.6554), Logistic Regression (0.6525), MLP (0.6525), and Decision Tree (0.6270).
LightGBM is our champion: highest OOT score, fast 10.9-second training, strong Dev calibration, and exact millisecond TreeSHAP explanations.
-->

---

# Result 2: Channel Risk Drives the Biggest Gain

<div class="fig-wrap">
  <img src="./assets/simple_04_feature_ablation.png" style="max-height: 415px;" alt="Feature tier progression on Locked OOT Test" />
</div>

<div class="callout green">
  Safe dealer, branch &amp; pincode encoding (<code>F1 &rarr; F2_safe</code>) delivers <strong>+0.0115 to +0.0180</strong> AUC gain across models.
</div>

<!--
[Time: 8:30 - 9:25 | 55s]
Answering Question 2: separating unscored bureau codes and adding domain ratios (F0 to F1) gives a steady +0.0023 average gain across models.
The biggest breakthrough comes from adding leak-free out-of-fold risk encoding for dealerships, branches, and pincodes (F1 to F2_safe), lifting LightGBM by +0.0115 AUC (and Logistic Regression by +0.0180), with less than 0.85% unseen cold-start entities.
-->

---

# Result 3: Why Random Splitting Lies

<div class="fig-wrap">
  <img src="./assets/simple_05_random_vs_oot.png" style="max-height: 415px;" alt="Random 80/20 vs Locked OOT AUC bias and calibration jump" />
</div>

<div class="callout red">
  Random 80/20 splitting inflates AUC by <strong>+0.01</strong> and completely hides a <strong>30&times;</strong> calibration error jump.
</div>

<!--
[Time: 9:25 - 10:25 | 60s]
Answering Question 3: this is why time-based validation is non-negotiable in credit risk.
On the left, mixing all dates via random 80/20 splitting artificially inflates ROC-AUC by roughly +0.01 across every model because same-day promotional waves leak across train and test.
Even more dangerously on the right, random testing makes LightGBM look almost perfectly calibrated (ECE 0.0016), completely masking a 30-fold surge to 0.0491 when late-October default rates jump 5 percentage points.
-->

---

# Result 4: Why SMOTE Fails on Tabular Trees

<div class="fig-wrap">
  <img src="./assets/simple_06_smote_trap.png" style="max-height: 415px;" alt="Imbalance strategies comparison on Locked OOT Test" />
</div>

<div class="callout red">
  <code>SMOTE 1.0</code> drops LightGBM AUC to <strong>0.6252</strong> (&minus;0.037); <strong>Natural Prior</strong> wins Brier (<code>0.1810</code>) &amp; calibration vs. class weighting (<code>ECE = 0.211</code>).
</div>

<!--
[Time: 10:25 - 11:20 | 55s]
Answering Question 4: strictly fold-isolated SMOTE actively hurts LightGBM, dropping OOT AUC from 0.6621 down to 0.6252. Why? Because interpolating synthetic rows between binary KYC and one-hot flags creates unrealistic fractional values that trees overfit.
Meanwhile, mild weighting (+0.0002 AUC) worsens calibration (ECE 0.073 vs 0.049) and Brier score, while balanced weighting quadruples calibration error to 0.211. Training on natural class priors wins Brier score (0.1810) and keeps probabilities trustworthy.
-->

---

# Result 5: Cutting Financial Loss Nearly in Half

<div class="fig-wrap">
  <img src="./assets/simple_07_threshold_impact.png" style="max-height: 415px;" alt="Default recall and portfolio principal loss across decision thresholds" />
</div>

<div class="callout green">
  Moving the cutoff from <code>0.50</code> to the 5:1 cost threshold (<code>0.17</code>) cuts principal loss from <strong>13.12% &rarr; 7.13%</strong>.
</div>

<!--
[Time: 11:20 - 12:20 | 60s]
Instead of synthetic oversampling, adjusting the decision threshold on natural probabilities transforms financial impact.
The naive 0.50 threshold catches only 1.4% of defaults and suffers 13.12% principal-weighted loss.
Applying our Dev-frozen 5:1 Bayesian cost threshold (flagging loans with risk >= 16.7%) boosts default capture to 75.6% and cuts principal-weighted portfolio loss nearly in half — down to 7.13%.
-->

---

# Result 6: What Drives the Model? (Explainability)

<div class="fig-wrap">
  <img src="./assets/simple_08_shap_drivers.png" style="max-height: 415px;" alt="TreeSHAP risk driver groups and 5.05x decile lift" />
</div>

<div class="callout">
  Risk ranking climbs smoothly <strong>5.05&times;</strong> across deciles (9.4% &rarr; 47.2%), led by dealer/region proxies (<strong>28.9%</strong>) &amp; LTV (<strong>23.8%</strong>).
</div>

<!--
[Time: 12:20 - 13:20 | 60s]
Exact TreeSHAP explanations stay remarkably consistent across time (Spearman rho = 0.973) and across XGBoost vs LightGBM (0.974).
On the left, dealer/region channel risk accounts for 28.9% of total model impact, followed by loan terms & LTV (23.8%) and existing accounts (19.4%).
On the right, actual OOT default rates rise strictly monotonically 5.05x from 9.4% in the safest decile D1 to 47.2% in D10 — though accuracy is slightly lower for thin-file borrowers (0.645 vs 0.683 for scored borrowers), where dealer proxies can dominate errors.
-->

---

# From Model to Action: 3-Tier Underwriting Policy

<div class="fig-wrap">
  <img src="./assets/fig_underwriting_policy.png" style="max-height: 415px;" alt="Three-tier human-in-the-loop underwriting policy" />
</div>

<div class="callout green">
  Combined <strong>Tier 2 + Tier 3</strong> capture <strong>75.6%</strong> of defaults, while human review prevents unfair auto-rejections from dealer/region proxies.
</div>

<!--
[Time: 13:20 - 14:10 | 50s]
Because flagging 59% of applicants is too broad for blanket automatic rejections — and dealer/region proxies carry 28.9% SHAP weight — we turn LightGBM into a practical Three-Tier Human-in-the-Loop Policy:
Tier 1 auto-approves the safest 41% (<16.7% risk), adding a quick income check for high-LTV thin-file loans;
Tier 2 sends the middle 44% to phone verification — together with Tier 3 (15%), flagging risk >= 16.7% captures 75.6% of defaults without unfairly rejecting good borrowers in risky pincodes;
Tier 3 targets the top 15% riskiest loans for higher down-payment counter-offers backed by clear SHAP reason codes.
-->

---

# Conclusions & Next Steps

<div class="cols-2">
  <div class="card" style="border-top: 4px solid var(--hcmut-header);">
    <div class="card-title"><span class="badge badge-sm">&check;</span> 4 Key Conclusions</div>
    <ul style="font-size: 18px;">
      <li><strong>LightGBM leads</strong> on future loans (<code>0.6621</code> AUC, <code>10.9s</code> fit).</li>
      <li><strong>Channel OOF encoding</strong> adds the biggest lift (<code>+0.012</code> to <code>+0.018</code>).</li>
      <li><strong>Always test Out-of-Time</strong> &mdash; random splits hide a <code>30&times;</code> calibration jump.</li>
      <li><strong>Tune cutoffs, not SMOTE</strong> &mdash; cuts principal loss <strong>13.1% &rarr; 7.1%</strong>.</li>
    </ul>
  </div>

  <div class="card" style="border-top: 4px solid var(--hcmut-cyan);">
    <div class="card-title"><span class="badge badge-sm">&rarr;</span> 3 Next Steps for Production</div>
    <ul style="font-size: 18px;">
      <li><strong>Close thin-file gap:</strong> Add income, DTI, or cashflow data to lift the <code>0.662</code> ceiling.</li>
      <li><strong>Govern proxy risk:</strong> Cap dealer/region bias and refresh channel encodings monthly.</li>
      <li><strong>Track seasonal drift:</strong> Recalibrate baseline risk during festival waves &amp; audit rejected loans.</li>
    </ul>
  </div>
</div>

<!--
[Time: 14:10 - 14:50 | 40s]
To wrap up: tuned LightGBM with safe channel encoding leads all models; strict Out-of-Time validation saves us from optimistic bias and hidden calibration drift; and natural priors paired with a cost-sensitive threshold beat SMOTE while nearly halving portfolio loss.
Going forward, adding borrower income/cashflow signals, governing channel proxy fairness, and monthly base-rate recalibration will make the pipeline production-ready.
-->

---

<!-- _class: end -->
<!-- _paginate: false -->

<div class="end-title">- THE END -</div>
<div class="end-sub">Thank you for your attention</div>

<div class="end-block">
  <span class="end-label">Course &amp; Source Code:</span><br/>
  CO3135 Programming for AI &amp; Data Science &mdash; Group 9, Class CC01<br/>
  <code>https://github.com/kortav0103/vehicle-loan-default-prediction</code>
</div>

<div class="end-block">
  <span class="end-label">Presenter:</span><br/>
  Dương Đăng Khoa (2352551) &mdash; HCMUT CSE
</div>

<!--
[Time: 14:50 - 15:00 | 10s]
Thank you very much for your attention! I am happy to answer any questions.
-->
