# Machine Learning and Recommendation Systems

Team presentation (Basic track, 40 minutes): how platforms such as Netflix, YouTube, Spotify and Amazon use machine learning to predict what each user will want next.

## Links

| Material | URL |
|---|---|
| This repository | `https://github.com/[your-github-username]/[repository-name]` |
| YouTube recording | `https://youtu.be/[video-id]` |
| PowerPoint (.pptx) | `https://github.com/[your-github-username]/[repository-name]/blob/main/presentation.pptx` |
| PDF viewing copy | `https://github.com/[your-github-username]/[repository-name]/blob/main/presentation.pdf` |

## Authors

| Name | Student ID | GitHub repository |
|---|---|---|
| [Full name 1] | [000000] | `https://github.com/[username-1]/[repository-name]` |
| Joseph Ziki | [73861] | `https://github.com/Dkae73777/machine-learning-recommendation-systems/edit/main/` |
| [Full name 3] | [000000] | `https://github.com/[username-3]/[repository-name]` |

Each team member publishes a complete copy of this repository on their own course GitHub account.

## Repository structure

```
presentation-topic-name/
├── README.md                  # links, authors, outline and references
├── presentation.pptx          # editable slides with full speaker notes
├── presentation.pdf           # viewing copy
└── doc/
    ├── demo_recommender.py    # reproducible demo (NumPy only)
    └── demo_output.txt        # output shown on slides 18–20
```

## Outline (25 slides, about 40 minutes)

| # | Section | Slides | Time |
|---|---|---|---|
| 1 | Introduction: title, agenda | 1–2 | 3 min |
| 2 | Why recommenders matter: business impact, problem definition | 3–4 | 4 min |
| 3 | ML foundations and data: learning paradigms, explicit vs implicit feedback, sparsity | 5–7 | 5 min |
| 4 | Core approaches: content-based, collaborative filtering, matrix factorization, hybrids, deep learning | 8–12 | 9 min |
| 5 | Evaluation and production: multi-stage funnel, offline metrics, A/B testing | 13–15 | 5 min |
| 6 | Challenges and ethics: cold start, popularity bias, GDPR, Digital Services Act | 16–17 | 4 min |
| 7 | Demo: setup, results, example recommendations | 18–20 | 5 min |
| 8 | Wrap-up: case studies, future trends, takeaways, references, Q&A | 21–25 | 5 min |

Full speaker notes for every slide are in `presentation.pptx` (View → Notes).

## Demo

The demo compares four rating predictors on a synthetic dataset of 200 users × 60 films (2,383 ratings, 80% of the matrix empty), with an 80/20 train/test split and a fixed random seed.

```bash
pip install numpy
python doc/demo_recommender.py
```

Expected results:

| Model | Test RMSE |
|---|---|
| Global mean | 0.963 |
| User + item bias | 0.784 |
| Item-based CF (k = 15) | 0.675 |
| Matrix factorization (k = 4, SGD) | 0.619 |

Precision@5: matrix factorization 0.114 vs. most-popular baseline 0.062.

## References

1. Bennett, J., & Lanning, S. (2007). The Netflix Prize. *Proceedings of KDD Cup and Workshop*.
2. Cheng, H.-T., et al. (2016). Wide & deep learning for recommender systems. *Proceedings of the 1st Workshop on Deep Learning for Recommender Systems*. https://doi.org/10.1145/2988450.2988454
3. Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. *Proceedings of ACM RecSys*. https://doi.org/10.1145/2959100.2959190
4. European Union. (2022). Regulation (EU) 2022/2065 on a Single Market for Digital Services (Digital Services Act). https://eur-lex.europa.eu/eli/reg/2022/2065/oj
5. Gomez-Uribe, C. A., & Hunt, N. (2015). The Netflix recommender system: Algorithms, business value, and innovation. *ACM Transactions on Management Information Systems, 6*(4). https://doi.org/10.1145/2843948
6. Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM Transactions on Interactive Intelligent Systems, 5*(4). https://doi.org/10.1145/2827872
7. He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). Neural collaborative filtering. *Proceedings of WWW*. https://doi.org/10.1145/3038912.3052569
8. Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems, 20*(4). https://doi.org/10.1145/582415.582418
9. Kang, W.-C., & McAuley, J. (2018). Self-attentive sequential recommendation. *Proceedings of IEEE ICDM*. https://doi.org/10.1109/ICDM.2018.00035
10. Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8), 30–37. https://doi.org/10.1109/MC.2009.263
11. Linden, G., Smith, B., & York, J. (2003). Amazon.com recommendations: Item-to-item collaborative filtering. *IEEE Internet Computing, 7*(1), 76–80. https://doi.org/10.1109/MIC.2003.1167344
12. MacKenzie, I., Meyer, C., & Noble, S. (2013). How retailers can keep up with consumers. McKinsey & Company.
13. Rajput, S., et al. (2023). Recommender systems with generative retrieval. *Advances in Neural Information Processing Systems (NeurIPS)*.
14. Ricci, F., Rokach, L., & Shapira, B. (Eds.). (2022). *Recommender Systems Handbook* (3rd ed.). Springer.
15. Solsman, J. E. (2018, January 10). YouTube's AI is the puppet master over most of what you watch. *CNET*.
16. Sun, F., et al. (2019). BERT4Rec: Sequential recommendation with bidirectional encoder representations from transformer. *Proceedings of ACM CIKM*. https://doi.org/10.1145/3357384.3357895
