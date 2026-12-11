"""Render tables and vector graphics from the saved numerical results only."""
import json
import numpy as np
import pandas as pd

from data import OUT, ROOT

GEN = ROOT / "reports/generated"
GEN.mkdir(exist_ok=True)
m = pd.read_csv(OUT/"metrics.csv").set_index(["model","split"])
grid = pd.read_csv(OUT/"search.csv")
hyp = pd.read_csv(OUT/"hypotheses.csv")
stab = pd.read_csv(OUT/"stability.csv")
bins = pd.read_csv(OUT/"bins.csv")
diag = pd.read_csv(OUT/"diagnostics.csv")
pred = pd.read_csv(OUT/"predictions.csv")
select = json.loads((OUT/"selection.json").read_text())
selected = next(k for k,v in select["finalists"].items() if v==select["winner"])
series = pred[(pred.model==selected)&(pred.split=="cv")]


def coords(points):
    return " ".join(f"({float(x):.6g},{float(y):.6g})" for x,y in points)


def axis(options, plots):
    return "\\begin{tikzpicture}\n\\begin{axis}[" + options + "]\n" + "\n".join(plots) + "\n\\end{axis}\n\\end{tikzpicture}"


def plot(style, points):
    return "\\addplot[" + style + "] coordinates {" + coords(points) + "};"


def render(lang):
    ru = lang == "ru"

    def tr(r,e):
        return r if ru else e

    def fmt(x, digits=3):
        value = f"{x:.{digits}f}"
        if value == "-0."+"0"*digits:
            value = value[1:]
        return value.replace(".", ",") if ru else value

    def write(name, content):
        (GEN/f"{name}_{lang}.tex").write_text(content+"\n")

    def rows(name, records):
        body = "\n".join(" & ".join(map(str,row))+r" \\" for row in records)
        write(name, r"\def\rows" + name + "{" + body + "}")

    # Describe the fixed test predictions by outcome without fitting another model.
    counts = {}
    for model, prefix in [("scale_raw", "Raw"), ("scale_sqrt", "Root")]:
        test = pred[(pred.model == model) & (pred.split == "test")]
        for active, group in test.groupby(test.y > 0):
            suffix = "Active" if active else "Zero"
            counts[suffix + "Count"] = len(group)
            counts[prefix + suffix] = fmt((group.y - group.prediction).abs().mean())
    write("outcomes", "\n".join(f"\\def\\{key}{{{value}}}" for key, value in counts.items()))

    labels = {"mean":tr("Среднее","Mean"),"ols_add":tr("МНК, степень 1","OLS, degree 1"),
              "ols_physical":tr("МНК, 3 взаимодействия","OLS, 3 interactions"),
              "ols_pair":tr("МНК, степень 2","OLS, degree 2"),"ridge":"Ridge",
              "lasso":"Lasso","enet":"Elastic Net"}
    for mode,splits in [("fit",["train","cv"]),("holdout",["test","transfer"])]:
        rows(mode,[[label]+[fmt(m.loc[(key,s),v]) for s in splits for v in ("mae","rmse","r2")]
                   for key,label in labels.items()])
    rows("hyp",[["H1" if h.hypothesis=="morphology" else "H2",h.n1,h.n0,fmt(h.mean1),fmt(h.mean0),
                 fmt(h.difference),"["+fmt(h.low)+"; "+fmt(h.high)+"]"] for h in hyp.itertuples()])
    rows("target",[[label,fmt(float(select["finalists"]["scale_"+key].split("/")[2]),1),
          *[fmt(m.loc[("scale_"+key,s),v]) for s in ("cv","test") for v in ("mae","rmse")],
          fmt(100*m.loc[("scale_"+key,"test"),"negative"],1),fmt(m.loc[("scale_"+key,"test"),"bias"])]
          for key,label in [("raw","$y$"),("sqrt",r"$\sqrt y$"),("log",r"$\log(1+y)$")]])
    dispersion = pd.read_csv(OUT/"scale_bins.csv").set_index(["scale","bin"])
    rows("spread", [[label, *[fmt(dispersion.loc[(key,b),v]) for b in (1,5)
                        for v in ("mean_residual","variance_residual")]]
                    for key,label in [("raw","$y$"),("sqrt",r"$\sqrt y$"),("log",r"$\log(1+y)$")]])
    aliases = {"zurich_E":tr("Класс E","Class E"),"activity_2":tr("Активность 2","Activity 2"),
               "previous_3":tr("Предыстория 3","Prior activity 3"),"distribution_C":tr("Распределение C","Distribution C"),
               "area_2":tr("Большая площадь","Large area")}
    rows("stability",[[aliases[t.feature],fmt(t.beta),"["+fmt(t.low)+"; "+fmt(t.high)+"]",
         fmt(100*t.positive,1),aliases[t.peer],fmt(t.correlation,2),fmt(t.without_peer)] for t in stab.itertuples()])
    text = [r"\pgfkeys{/pgf/number format/use comma}" if ru else r"\pgfkeys{/pgf/number format/use period}"]
    for basis,style,title in [("add","black,mark=o",tr("Степень 1","Degree 1")),
                              ("pair","black,dashed,mark=triangle",tr("Степень 2","Degree 2"))]:
        g=grid[(grid.family=="ridge")&(grid.target=="raw")&(grid.basis==basis)].sort_values("alpha")
        text.extend([plot(style,zip(g.alpha,g.rmse)),"\\addlegendentry{"+title+"}"])
    penalty_label = tr(r"Сила штрафа $\alpha$", r"Penalty strength $\alpha$")
    error_label = tr("RMSE, вспышки", "RMSE (flares)")
    curve_axes = (r"width=.85\linewidth,height=4.75cm,xmode=log,log basis x=10,"
                 + f"xlabel={{{penalty_label}}},ylabel={{{error_label}}},"
                 + "legend pos=north east,ymajorgrids,grid style={gray!25}")
    write("curve", axis(curve_axes, text))
    opts = r"width=.48\linewidth,height=5.25cm,scale only axis=false,"
    labels_x=tr("Прогноз, вспышки","Predicted count (flares)")
    options = lambda x,y: "xlabel={"+x+"},ylabel={"+y+"},"
    plots = []
    for residual in [False,True]:
        yy=series.y-series.prediction if residual else series.y
        # Identical coordinates are overplotted. Draw each distinct position only once.
        points=np.unique(np.round(np.column_stack([series.prediction,yy]),6),axis=0)
        ref = [(0,0),(1.85,0)] if residual else [(0,0),(1.85,1.85)]
        plots.append(axis(opts+options(labels_x,tr("Остаток, вспышки","Residual (flares)") if residual else tr("Число вспышек","Observed count (flares)"))
                 +"xmin=-0.08,xmax=1.9,xtick={0,0.5,1,1.5},ytick={0,2,4,6,8}",
                 [text[0],plot("only marks,mark=*,mark size=0.8pt,gray",points),plot("black,dashed",ref)]))
    opts3=opts+options(tr("Среднее число вспышек","Mean flare count"),tr("Дисперсия, вспышки$^2$","Variance (flares$^2$)"))
    plots.append(axis(opts3+"xmin=0,xmax=0.92,ymin=0,ymax=2.3,xtick={0,0.2,0.4,0.6,0.8}",
                [text[0],plot("black,dashed",[(0,0),(.9,.9)]),plot("only marks,mark=*,mark size=2pt",zip(bins.mean_y,bins.var_y))]))
    opts4=opts+options(tr("Класс области","Zurich class"),tr("Средний остаток, вспышки","Mean residual (flares)"))
    plots.append(axis(opts4+"xtick={1,2,3,4,5},xticklabels={"+",".join(diag.zurich)+"},xmin=.5,xmax=5.5,ymin=-.12,ymax=.19",
                [text[0],plot("black,dashed",[(.5,0),(5.5,0)]),plot("only marks,mark=*,mark size=2pt",zip(range(1,6),diag.mean_residual))]))
    write("diagnostic",plots[0]+r"\hfill"+plots[1]+"\n\n"+plots[2]+r"\hfill"+plots[3])


for language in ["ru","en"]:
    render(language)
