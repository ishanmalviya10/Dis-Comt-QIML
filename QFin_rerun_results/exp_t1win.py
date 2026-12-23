import os, pickle, time
exec(open("/home/claude/qfin/nb/pipeline_setup.py").read())
h = 5
X, y = T1[h]["X"], T1[h]["y"]
models = {"QSVM": None,
          "LogReg": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
          "RBF_SVM": lambda: SVC(C=1.0, gamma=0.05, class_weight="balanced", random_state=SEED),
          "RF": lambda: RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=SEED),
          "XGB": lambda: xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                                           colsample_bytree=0.8, objective="multi:softmax", num_class=3,
                                           random_state=SEED, verbosity=0, n_jobs=1)}
res = {}
for cap in [252, 756, 1260, None]:
    for nm, mk in models.items():
        if cap is None and nm != "QSVM" and False: pass
        t0 = time.time(); f1s = []; preds = []
        for tr, te in walk_forward(len(X), h):
            if cap is not None: tr = tr[-cap:]
            sc = StandardScaler().fit(X[tr])
            if nm == "QSVM":
                yp = qsvm_trend(sc.transform(X[tr]), y[tr], sc.transform(X[te]), y[te])[0]
            else:
                yp = mk().fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
            f1s.append(f1_score(y[te], yp, average="macro", zero_division=0)); preds.append((te, yp))
        res[(cap, nm)] = dict(f1=f1s, preds=preds, seconds=time.time() - t0)
        print(cap, nm, round(np.mean(f1s), 4), round(time.time() - t0, 1), flush=True)
        pickle.dump(res, open("/home/claude/qfin/rerun/t1_windows.pkl", "wb"))
