import ROOT
import os
from ROOT import TCanvas, TLatex, TLegend, TGraphAsymmErrors
ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)

# set global variables
era = os.environ.get('ERA', '2016postVFP_data_syst')
data_sample = os.environ.get('DATA', 'DoubleMuon')
prompt_samples = os.environ.get('PROMPT_SAMPLES', 'DY,WJets').split(',')   # prompt subtraction에 쓸 MC
fake_root = os.environ.get('FAKE_ROOT', '/data6/Users/snuintern2/fake')   # {fake_root}/{era}/{sample}.root
paths = ["Mu8", "Mu17"]

etaBinColors = [ROOT.kAzure + 1, ROOT.kOrange + 1, ROOT.kRed]

outdir = os.environ.get('PLOT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), "yes/syst"))
os.makedirs(outdir, exist_ok=True)


def get_hist(sample, histkey, allow_missing=False):
    fkey = f"{fake_root}/{era}/{sample}.root"
    if not os.path.exists(fkey):
        raise FileNotFoundError(f"File does not exist: {fkey}")

    f = ROOT.TFile.Open(fkey)
    if not f or f.IsZombie():
        raise IOError(f"Cannot open ROOT file: {fkey}")

    h = f.Get(histkey)
    if not h:
        f.Close()
        if allow_missing:
            return None
        raise ValueError(f"Histogram '{histkey}' not found in {fkey}")

    h.SetDirectory(0)
    f.Close()
    return h


# -------------------------------------------------------------------
# Step 1: ZEnriched 영역에서 trigger path 별 MC normalization 추출
#   MC 는 analyzer 에서 full lumi 로 normalize 되어 있으므로 (prescale 미반영),
#   scale = N_data(Z peak) / N_MC(Z peak) 가 그 path 의 유효 prescaled lumi 비율
# -------------------------------------------------------------------
scales = {}
for path in paths:
    n_data = get_hist(data_sample, f"{path}/ZEnriched/mll").Integral()
    n_mc = 0.
    for sample in prompt_samples:
        h = get_hist(sample, f"{path}/ZEnriched/mll", allow_missing=True)
        if h:
            n_mc += h.Integral()
    scales[path] = n_data / n_mc
    print(f"[{era}] {path}: N_data(Z) = {n_data:.1f}, N_MC(Z) = {n_mc:.1f}, scale = {scales[path]:.5g}")


# -------------------------------------------------------------------
# Step 2: MeasReg 에서 data - scale * (prompt MC) 로 prompt 오염 제거
#   MC 는 gen-matching 된 prompt 성분만 뺀다 (MC 의 fake 성분은
#   데이터의 fake 에 이미 포함된 것이므로 빼면 안 됨)
#
#   syst : fake.cc 의 MeasReg 서브디렉토리 (Central / AwayJetPt30 / AwayJetPt60)
#          예전 fake 출력에는 syst 디렉토리가 없을 수 있으므로,
#          없으면 None 을 반환하고 해당 variation 은 건너뛴다
#   sf   : prompt subtraction normalization 에 곱하는 계수
#          (PromptUp/Down variation 용, 1 ± PROMPT_UNC)
# -------------------------------------------------------------------
PROMPT_UNC = float(os.environ.get('PROMPT_UNC', 0.3))   # prompt normalization ±30%
SHOW_SYST = os.environ.get('SHOW_SYST', '1') != '0'     # 1 이면 syst 를 플롯에 안 그림

def make_subtracted(path, wp, syst="Central", sf=1.0):
    h = get_hist(data_sample, f"{path}/MeasReg/{syst}/{wp}/fake_ptcorr_abseta",
                 allow_missing=(syst != "Central"))
    if h is None:
        return None
    h.SetName(f"sub_{path}_{syst}_{wp}_{sf:g}")
    for sample in prompt_samples:
        hp = get_hist(sample, f"{path}/MeasReg/{syst}/{wp}/prompt/fake_ptcorr_abseta",
                      allow_missing=True)
        if hp:
            h.Add(hp, -scales[path] * sf)

    # subtraction 후 음수 bin 은 0 으로 (통계 요동 / MC 과대평가 보호)
    for ix in range(1, h.GetNbinsX() + 1):
        for iy in range(1, h.GetNbinsY() + 1):
            if h.GetBinContent(ix, iy) < 0:
                print(f"  WARNING: negative bin after subtraction: {path} {syst} {wp} "
                      f"sf={sf:g} (ix={ix}, iy={iy}, {h.GetBinContent(ix, iy):.1f}) -> set to 0")
                h.SetBinContent(ix, iy, 0.)
    return h


def make_ratio2D(loose2D, tight2D, name):
    # 데이터 히스토그램은 weight=1 이라 Sumw2 가 없을 수 있다;
    # 없으면 Divide 후 에러가 sqrt(ratio) 로 잘못 계산되므로 먼저 켜 준다
    for h in (loose2D, tight2D):
        if h.GetSumw2N() == 0:
            h.Sumw2()
    ratio = tight2D.Clone(name)
    ratio.SetDirectory(0)
    ratio.Divide(loose2D)   # subtraction 후엔 binomial 이 아니므로 일반 error propagation
    return ratio


# Mu8 covers the low-pT region, Mu17 covers the high-pT region;
# switchPt is the ptCorr edge where we hand off from one trigger to the other
switchPt = 30.


def stitch(rdict, name):
    fr = rdict["Mu8"].Clone(name)
    fr.SetDirectory(0)
    fr.SetTitle("")
    for ix in range(1, fr.GetNbinsX() + 1):
        upedge = fr.GetXaxis().GetBinUpEdge(ix)
        ratio = rdict["Mu8"] if upedge <= switchPt else rdict["Mu17"]
        for iy in range(1, fr.GetNbinsY() + 1):
            fr.SetBinContent(ix, iy, ratio.GetBinContent(ix, iy))
            fr.SetBinError(ix, iy, ratio.GetBinError(ix, iy))
    return fr


def build_fr(name, syst="Central", sf=1.0):
    """prompt-subtracted stitched FR 하나 생성. syst 입력이 없으면 None."""
    rdict = {}
    for path in paths:
        loose_sub = make_subtracted(path, "loose", syst, sf)
        tight_sub = make_subtracted(path, "tight", syst, sf)
        if loose_sub is None or tight_sub is None:
            print(f"  {name}: '{syst}' not found in input (rerun fake with the updated code) -> skip")
            return None, None
        rdict[path] = make_ratio2D(loose_sub, tight_sub, f"fr_{name}_{path}")
    return stitch(rdict, name), rdict


# central FR: this is the histogram bkg.cc reads (name must stay "FR")
fr, ratios = build_fr("FR")

ratios_raw = {}  # subtraction 없이 (비교용 플롯)
for path in paths:
    loose_raw = get_hist(data_sample, f"{path}/MeasReg/Central/loose/fake_ptcorr_abseta")
    tight_raw = get_hist(data_sample, f"{path}/MeasReg/Central/tight/fake_ptcorr_abseta")
    ratios_raw[path] = make_ratio2D(loose_raw, tight_raw, f"frraw_{path}")

# systematic variations (bkg.cc 가 FR_<name> 으로 읽어서 uncertainty 로 전파)
#   PromptUp/Down  : prompt subtraction normalization ±PROMPT_UNC
#   AwayJetPt30/60 : FR 측정 영역의 away jet pT 컷 변형 (fake 출력에 있을 때만)
#   AwayJetPt20, AwayJetB : the D24B production only (AN-25-154 MotherJetPt down for muons; RequireHeavyTag with the
#                  away jet UParT-medium tagged). Written for review; FR_syst and bkg.cc's fixed list leave them out.
variations = {}
variations["FR_PromptUp"], _ = build_fr("FR_PromptUp", sf=1.0 + PROMPT_UNC)
variations["FR_PromptDown"], _ = build_fr("FR_PromptDown", sf=1.0 - PROMPT_UNC)
variations["FR_AwayJetPt30"], _ = build_fr("FR_AwayJetPt30", syst="AwayJetPt30")
variations["FR_AwayJetPt60"], _ = build_fr("FR_AwayJetPt60", syst="AwayJetPt60")
variations["FR_AwayJetPt20"], _ = build_fr("FR_AwayJetPt20", syst="AwayJetPt20")
variations["FR_AwayJetB"], _ = build_fr("FR_AwayJetB", syst="AwayJetB")


# -------------------------------------------------------------------
# Step 2b: per-bin systematic uncertainty maps (central 대비 편차)
#   prompt   : max(|PromptUp - C|, |PromptDown - C|)  (prompt subtraction ±PROMPT_UNC)
#   awayjet  : max(|AwayJetPtXX - C|)                 (away jet pT 컷 변형, 있을 때만)
#   total    : 두 source 를 quadrature 로 합침
#   -> region (pT, |eta|) 별로 어느 곳이 syst-dominant 인지 보기 위한 맵
# -------------------------------------------------------------------
def build_syst_maps(central, variations):
    h_prompt = central.Clone("fr_syst_prompt");  h_prompt.SetDirectory(0); h_prompt.Reset()
    h_away   = central.Clone("fr_syst_awayjet"); h_away.SetDirectory(0);   h_away.Reset()
    h_total  = central.Clone("fr_syst");         h_total.SetDirectory(0);  h_total.Reset()
    prompt_vars = [variations.get("FR_PromptUp"), variations.get("FR_PromptDown")]
    away_vars   = [variations.get("FR_AwayJetPt30"), variations.get("FR_AwayJetPt60")]
    for ix in range(1, central.GetNbinsX() + 1):
        for iy in range(1, central.GetNbinsY() + 1):
            c = central.GetBinContent(ix, iy)
            dprompt = max([abs(v.GetBinContent(ix, iy) - c) for v in prompt_vars if v], default=0.)
            daway   = max([abs(v.GetBinContent(ix, iy) - c) for v in away_vars if v],   default=0.)
            h_prompt.SetBinContent(ix, iy, dprompt)
            h_away.SetBinContent(ix, iy, daway)
            h_total.SetBinContent(ix, iy, (dprompt**2 + daway**2) ** 0.5)
    return h_total, h_prompt, h_away

fr_syst, fr_syst_prompt, fr_syst_away = build_syst_maps(fr, variations)

# save the ROOT file for bkg.cc
outroot = f"{fake_root}/{era}/FR2D_DATA.root"
fout = ROOT.TFile(outroot, "RECREATE")
fr.Write("FR")
fr_syst.Write("FR_syst")   # total per-bin syst (bkg.cc 는 무시, 검토용)
for name, h in variations.items():
    if h:
        h.Write(name)
fout.Close()
saved = ["FR", "FR_syst"] + [n for n, h in variations.items() if h]
print(f"Saved {outroot} ({', '.join(saved)})")


# -------------------------------------------------------------------
# per-region syst breakdown: 어느 (pT, |eta|) bin 이 syst-dominant 인지 텍스트로
# -------------------------------------------------------------------
print(f"\n[syst breakdown] ptCorr x |eta| :   FR     stat    prompt  awayjet  syst(tot)  rel.syst")
worst = (-1., "")
for iy in range(1, fr.GetNbinsY() + 1):
    ylo, yhi = fr.GetYaxis().GetBinLowEdge(iy), fr.GetYaxis().GetBinUpEdge(iy)
    for ix in range(1, fr.GetNbinsX() + 1):
        c = fr.GetBinContent(ix, iy)
        if c == 0:
            continue
        xlo, xhi = fr.GetXaxis().GetBinLowEdge(ix), fr.GetXaxis().GetBinUpEdge(ix)
        stat = fr.GetBinError(ix, iy)
        sp, sa = fr_syst_prompt.GetBinContent(ix, iy), fr_syst_away.GetBinContent(ix, iy)
        st = fr_syst.GetBinContent(ix, iy)
        rel = st / c
        print(f"  [{xlo:5.0f},{xhi:5.0f}]x[{ylo:.1f},{yhi:.1f}]: "
              f"{c:6.3f}  {stat:6.3f}  {sp:6.3f}  {sa:6.3f}   {st:6.3f}   {rel*100:5.1f}%")
        if rel > worst[0]:
            dom = "prompt" if sp >= sa else "awayjet"
            worst = (rel, f"ptCorr[{xlo:.0f},{xhi:.0f}] |eta|[{ylo:.1f},{yhi:.1f}] "
                          f"(rel {rel*100:.1f}%, dominated by {dom})")
if worst[0] >= 0:
    print(f"  -> syst-dominant region: {worst[1]}")


# -------------------------------------------------------------------
# Step 3: validation plot (1D combined, prompt-subtracted vs raw)
# -------------------------------------------------------------------
def make_combined_graph(rdict, iy, markerstyle):
    g = TGraphAsymmErrors()
    for ix in range(1, rdict["Mu8"].GetNbinsX() + 1):
        upedge = rdict["Mu8"].GetXaxis().GetBinUpEdge(ix)
        ratio = rdict["Mu8"] if upedge <= switchPt else rdict["Mu17"]

        x = ratio.GetXaxis().GetBinCenter(ix)
        xlo = x - ratio.GetXaxis().GetBinLowEdge(ix)
        xhi = ratio.GetXaxis().GetBinUpEdge(ix) - x
        y = ratio.GetBinContent(ix, iy)
        ey = ratio.GetBinError(ix, iy)
        n = g.GetN()
        g.SetPoint(n, x, y)
        g.SetPointError(n, xlo, xhi, ey, ey)
    g.SetMarkerStyle(markerstyle)
    return g


def make_band_graph(central, err, iy):
    # central FR ± syst 를 채워진 박스(E2)로 그리기 위한 그래프
    #   central / err 은 stitch 된 2D 맵 (fr, fr_syst) 을 그대로 사용
    g = TGraphAsymmErrors()
    for ix in range(1, central.GetNbinsX() + 1):
        x = central.GetXaxis().GetBinCenter(ix)
        xlo = x - central.GetXaxis().GetBinLowEdge(ix)
        xhi = central.GetXaxis().GetBinUpEdge(ix) - x
        y = central.GetBinContent(ix, iy)
        ey = err.GetBinContent(ix, iy)
        n = g.GetN()
        g.SetPoint(n, x, y)
        g.SetPointError(n, xlo, xhi, ey, ey)
    return g


cms = TLatex()
cms.SetTextSize(0.045)
cms.SetTextFont(61)
label = TLatex()
label.SetTextSize(0.035)
label.SetTextFont(42)
label.SetTextAlign(31)

etaBins = [0.0, 0.9, 1.6, 2.4]

c = TCanvas("c_combined", "", 800, 600)
c.SetGrid()
c.SetLeftMargin(0.12)
c.SetTopMargin(0.08)

legend = TLegend(0.45, 0.62, 0.90, 0.88)
legend.SetFillStyle(0)
legend.SetBorderSize(0)
legend.SetTextSize(0.03)
legend.SetNColumns(2)

graphs = []
bands = []
for iy in range(1, 4):
    g = make_combined_graph(ratios, iy, 20)        # closed: prompt-subtracted
    graw = make_combined_graph(ratios_raw, iy, 24)  # open: no subtraction
    for gr in (g, graw):
        gr.SetLineColor(etaBinColors[iy - 1])
        gr.SetMarkerColor(etaBinColors[iy - 1])
        gr.SetMarkerSize(0.7)
        gr.SetLineWidth(1)
    graw.SetLineStyle(2)
    # syst band (central FR ± total syst) 를 반투명 박스로 point 뒤에 깔아준다
    if SHOW_SYST:
        band = make_band_graph(fr, fr_syst, iy)
        band.SetFillColorAlpha(etaBinColors[iy - 1], 0.30)
        band.SetLineWidth(0)
        band.SetMarkerSize(0)
        bands.append(band)
    graphs += [g, graw]
    legend.AddEntry(g, f"{etaBins[iy-1]:.1f} < |#eta| < {etaBins[iy]:.1f} (sub.)", "lep")
    legend.AddEntry(graw, "no subtraction", "lep")
if SHOW_SYST:
    legend.AddEntry(bands[0], "syst. band", "f")

frame = c.DrawFrame(10, 0, 100, 0.9)
frame.GetXaxis().SetTitle("p_{T}^{corr}")
frame.GetYaxis().SetTitle("fake rate (#mu)")
frame.GetXaxis().SetTitleSize(0.04)
frame.GetYaxis().SetTitleSize(0.04)
frame.GetYaxis().SetTitleOffset(0.9)

for band in bands:
    band.Draw("2 same")   # E2: filled syst box, drawn under the points
for g in graphs:
    g.Draw("P same")

legend.Draw()

cms.DrawLatexNDC(0.12, 0.93, "CMS")
label.DrawLatexNDC(0.93, 0.93, f"2016preVFP, Mu8+Mu17 Prescaled (13TeV)")
#label.DrawLatexNDC(0.93, 0.93, f"{era.replace('_data', '')} data, Mu8+Mu17 Prescaled (13TeV)")

c.RedrawAxis()

outname = os.path.join(outdir, f"FakeRate1D_pre.png")
c.SaveAs(outname)
print(f"Saved {outname}")

# 2D map
c2 = TCanvas("c_fr2d", "", 800, 600)
c2.SetLeftMargin(0.12)
c2.SetTopMargin(0.08)
c2.SetRightMargin(0.13)
c2.SetLogx()

ROOT.gStyle.SetPaintTextFormat(".3f")
fr.GetXaxis().SetTitle("p_{T}^{corr}")
fr.GetXaxis().SetMoreLogLabels(True)
fr.GetYaxis().SetTitle("|#eta|")
fr.GetXaxis().SetTitleSize(0.04)
fr.GetYaxis().SetTitleSize(0.04)
fr.GetYaxis().SetTitleOffset(0.9)
fr.GetZaxis().SetRangeUser(0., 0.9)
fr.SetMarkerSize(1.2)
fr.Draw("COLZ TEXT E")

# 각 bin 아래쪽에 total syst 를 겹쳐서 (value±stat 는 ROOT 의 TEXT E 가, syst 는 여기서)
syst_tex = TLatex()
syst_tex.SetTextSize(0.02)
syst_tex.SetTextAlign(23)   # top-center
syst_tex.SetTextColor(ROOT.kGray + 3)
if SHOW_SYST:
    for ix in range(1, fr.GetNbinsX() + 1):
        xc = fr.GetXaxis().GetBinCenter(ix)
        for iy in range(1, fr.GetNbinsY() + 1):
            if fr.GetBinContent(ix, iy) == 0:
                continue
            ylo, yhi = fr.GetYaxis().GetBinLowEdge(iy), fr.GetYaxis().GetBinUpEdge(iy)
            ytxt = ylo + 0.22 * (yhi - ylo)   # 셀 하단 (value±stat 텍스트와 겹치지 않게)
            syst_tex.DrawLatex(xc, ytxt, f"#pm{fr_syst.GetBinContent(ix, iy):.3f}_{{syst}}")

cms.DrawLatexNDC(0.12, 0.93, "CMS")
label.DrawLatexNDC(0.93, 0.93, f"2016preVFP, Mu8+Mu17 Prescaled (13TeV)")
#label.DrawLatexNDC(0.93, 0.93, f"{era.replace('_data', '')} data, Mu8+Mu17 Prescaled (13TeV)")

c2.RedrawAxis()

outname = os.path.join(outdir, f"FakeRate2D_pre.png")
c2.SaveAs(outname)
print(f"Saved {outname}")
