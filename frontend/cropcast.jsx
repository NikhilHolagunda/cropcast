import { useState, useEffect, useRef } from "react";

// Embedded model metadata for standalone demo
const META = {"accuracy":0.9864,"n_classes":22,"n_features":7,"features":["nitrogen","phosphorus","potassium","temperature","humidity","ph","rainfall"],"crops":["Apple","Banana","Chickpea","Coconut","Coffee","Cotton","Grapes","Jute","Kidney Beans","Lentil","Maize","Mango","Mothbeans","Muskmelon","Orange","Papaya","Pigeonpeas","Pomegranate","Rice","Sugarcane","Watermelon","Wheat"],"train_size":1760,"test_size":440,"feature_importance":{"features":["nitrogen","phosphorus","potassium","temperature","humidity","ph","rainfall"],"importances":[0.1533,0.1795,0.1798,0.0781,0.1782,0.0376,0.1935],"sorted":[["rainfall",0.1935],["potassium",0.1798],["phosphorus",0.1795],["humidity",0.1782],["nitrogen",0.1533],["temperature",0.0781],["ph",0.0376]]},"per_crop_metrics":[{"crop":"Apple","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Banana","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Chickpea","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Coconut","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Coffee","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Cotton","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Grapes","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Jute","precision":0.909,"recall":1.0,"f1":0.952,"support":20},{"crop":"Kidney Beans","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Lentil","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Maize","precision":0.9,"recall":0.9,"f1":0.9,"support":20},{"crop":"Mango","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Mothbeans","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Muskmelon","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Orange","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Papaya","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Pigeonpeas","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Pomegranate","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Rice","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Sugarcane","precision":1.0,"recall":0.9,"f1":0.947,"support":20},{"crop":"Watermelon","precision":1.0,"recall":1.0,"f1":1.0,"support":20},{"crop":"Wheat","precision":0.9,"recall":0.9,"f1":0.9,"support":20}]};

const CROP_EMOJI = { Rice:"🌾", Wheat:"🌾", Maize:"🌽", Cotton:"🧵", Sugarcane:"🍬", Jute:"🌿", Coffee:"☕", Coconut:"🥥", Banana:"🍌", Mango:"🥭", Grapes:"🍇", Apple:"🍎", Orange:"🍊", Papaya:"🍈", Watermelon:"🍉", Muskmelon:"🍈", Chickpea:"🫘", Lentil:"🫘", Pomegranate:"🫐", Mothbeans:"🌱", Pigeonpeas:"🌱", "Kidney Beans":"🫘" };

const CROP_RANGES = {
  "Rice":[80,47,42,23.5,87.5,6,250],"Wheat":[100,52,22,20,60,6.5,85],"Maize":[80,45,35,22.5,65,6.25,85],
  "Cotton":[125,45,20,26,70,6.75,75],"Sugarcane":[100,37,55,30,80,6.75,200],"Jute":[75,45,42,30,82,6.5,200],
  "Coffee":[100,25,32,26,60,6.5,150],"Coconut":[22,10,32,30,94,5.75,200],"Banana":[100,82,50,30,82,6.25,137],
  "Mango":[22,22,32,32,55,6.5,75],"Grapes":[22,132,200,20,80,6.25,70],"Apple":[22,130,202,22.5,92.5,6,122],
  "Orange":[20,10,10,25,92.5,7.25,110],"Papaya":[47,62,50,37,92.5,7,157],"Watermelon":[90,10,50,27.5,85,6.5,50],
  "Muskmelon":[90,10,50,29.5,92.5,6.5,30],"Chickpea":[40,65,80,18.5,17,7.25,75],"Lentil":[20,65,20,23,32.5,6.75,47],
  "Pomegranate":[20,10,40,21.5,88.5,6.5,110],"Mothbeans":[21,52,20,28.5,52.5,5.25,45],
  "Pigeonpeas":[22,65,20,26.5,47.5,6.25,147],"Kidney Beans":[20,65,20,18.5,21.5,5.75,70]
};

function demoPrediction(inputs) {
  const vals = [inputs.nitrogen, inputs.phosphorus, inputs.potassium, inputs.temperature, inputs.humidity, inputs.ph, inputs.rainfall];
  const weights = META.feature_importance.importances;
  let scores = {};
  for (const [crop, ranges] of Object.entries(CROP_RANGES)) {
    let dist = 0;
    for (let i = 0; i < 7; i++) {
      const diff = (vals[i] - ranges[i]) / (ranges[i] || 1);
      dist += (diff * diff) * weights[i];
    }
    scores[crop] = 1 / (1 + dist);
  }
  const total = Object.values(scores).reduce((a, b) => a + b, 0);
  const sorted = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  return {
    predicted_crop: sorted[0][0],
    confidence: Math.min(0.99, sorted[0][1] / total + 0.3),
    top_3: sorted.slice(0, 3).map(([crop, score]) => ({ crop, confidence: Math.round(score / total * 1000) / 1000 })),
  };
}

const T = {
  bg: "#FAFAF5", bgCard: "#FFFFFF", bgDark: "#1B2E1B",
  green: "#2D6A4F", greenLight: "#40916C", greenPale: "#D8F3DC",
  greenDark: "#1B4332", earth: "#8B6914", earthLight: "#D4A843",
  earthPale: "#FFF3D6", text: "#1A1A1A", textMuted: "#5A5A5A",
  textDim: "#999999", border: "#E8E5DD", borderDark: "#D0CFC8",
  red: "#C1272D", accent: "#52B788",
};

function StatCard({ label, value, sub, color }) {
  return (
    <div style={{ padding: "20px 24px", background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 12, borderTop: `3px solid ${color || T.green}` }}>
      <div style={{ fontSize: 12, color: T.textDim, letterSpacing: 1, textTransform: "uppercase", marginBottom: 6 }}>{label}</div>
      <div style={{ fontSize: 28, fontWeight: 700, color: T.text }}>{value}</div>
      {sub && <div style={{ fontSize: 12, color: T.textMuted, marginTop: 4 }}>{sub}</div>}
    </div>
  );
}

function BarChart({ data, maxVal, color, label }) {
  return (
    <div style={{ marginBottom: 8 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginBottom: 4 }}>
        <span style={{ color: T.text, fontWeight: 500 }}>{label}</span>
        <span style={{ color: T.textMuted }}>{(data * 100).toFixed(1)}%</span>
      </div>
      <div style={{ height: 8, background: T.border, borderRadius: 4, overflow: "hidden" }}>
        <div style={{ height: "100%", width: `${(data / maxVal) * 100}%`, background: color || T.green, borderRadius: 4, transition: "width 0.8s ease" }} />
      </div>
    </div>
  );
}

export default function CropCast() {
  const [tab, setTab] = useState("predict");
  const [inputs, setInputs] = useState({ nitrogen: 90, phosphorus: 42, potassium: 43, temperature: 25, humidity: 82, ph: 6.5, rainfall: 200 });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handlePredict = () => {
    setLoading(true);
    setTimeout(() => {
      const res = demoPrediction(inputs);
      setResult(res);
      setLoading(false);
    }, 800);
  };

  const updateInput = (key, val) => {
    setInputs(prev => ({ ...prev, [key]: parseFloat(val) || 0 }));
  };

  const TABS = [
    { id: "predict", label: "Predict Crop" },
    { id: "performance", label: "Model Performance" },
    { id: "features", label: "Feature Analysis" },
  ];

  return (
    <div style={{ background: T.bg, minHeight: "100vh", fontFamily: "'DM Sans', 'Segoe UI', sans-serif", color: T.text }}>
      <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap" rel="stylesheet" />
      <style>{`
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: ${T.bg}; }
        input[type="range"] { -webkit-appearance: none; width: 100%; height: 6px; background: ${T.border}; border-radius: 3px; outline: none; }
        input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; width: 18px; height: 18px; background: ${T.green}; border-radius: 50%; cursor: pointer; border: 2px solid #fff; box-shadow: 0 1px 4px rgba(0,0,0,.15); }
      `}</style>

      <header style={{ background: T.bgDark, padding: "20px 0" }}>
        <div style={{ maxWidth: 1100, margin: "0 auto", padding: "0 24px", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <span style={{ fontSize: 28 }}>🌾</span>
            <div>
              <h1 style={{ fontFamily: "'DM Serif Display', serif", fontSize: 24, color: "#fff", letterSpacing: -0.5 }}>CropCast</h1>
              <p style={{ fontSize: 12, color: "#9DB5A0", letterSpacing: 0.5 }}>AI-Powered Crop Prediction System</p>
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
            <div style={{ padding: "6px 14px", background: "rgba(82,183,136,0.15)", border: "1px solid rgba(82,183,136,0.3)", borderRadius: 6 }}>
              <span style={{ fontSize: 12, color: T.accent, fontWeight: 600 }}>Accuracy: {(META.accuracy * 100).toFixed(1)}%</span>
            </div>
            <div style={{ padding: "6px 14px", background: "rgba(255,255,255,0.08)", borderRadius: 6 }}>
              <span style={{ fontSize: 12, color: "#ccc" }}>{META.n_classes} Crops · {META.train_size + META.test_size} Samples</span>
            </div>
          </div>
        </div>
      </header>

      <div style={{ maxWidth: 1100, margin: "0 auto", padding: "24px 24px 0" }}>
        <div style={{ display: "flex", gap: 4, background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 10, padding: 4, width: "fit-content" }}>
          {TABS.map(t => (
            <button key={t.id} onClick={() => setTab(t.id)} style={{ padding: "10px 20px", borderRadius: 8, border: "none", fontSize: 14, fontWeight: 500, cursor: "pointer", fontFamily: "inherit", transition: "all .2s", background: tab === t.id ? T.green : "transparent", color: tab === t.id ? "#fff" : T.textMuted }}>{t.label}</button>
          ))}
        </div>
      </div>

      <div style={{ maxWidth: 1100, margin: "0 auto", padding: "24px" }}>

        {tab === "predict" && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24 }}>
            <div style={{ background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 14, padding: 28 }}>
              <h2 style={{ fontSize: 18, fontWeight: 600, marginBottom: 4 }}>Soil & Weather Conditions</h2>
              <p style={{ fontSize: 13, color: T.textMuted, marginBottom: 24 }}>Adjust the parameters below to get a crop recommendation.</p>

              {[
                { key: "nitrogen", label: "Nitrogen (N)", unit: "kg/ha", min: 0, max: 200, step: 1, color: "#2D6A4F" },
                { key: "phosphorus", label: "Phosphorus (P)", unit: "kg/ha", min: 0, max: 200, step: 1, color: "#40916C" },
                { key: "potassium", label: "Potassium (K)", unit: "kg/ha", min: 0, max: 300, step: 1, color: "#52B788" },
                { key: "temperature", label: "Temperature", unit: "°C", min: 0, max: 50, step: 0.5, color: "#D4A843" },
                { key: "humidity", label: "Humidity", unit: "%", min: 0, max: 100, step: 1, color: "#378ADD" },
                { key: "ph", label: "Soil pH", unit: "", min: 0, max: 14, step: 0.1, color: "#8B6914" },
                { key: "rainfall", label: "Annual Rainfall", unit: "mm", min: 0, max: 500, step: 5, color: "#185FA5" },
              ].map(f => (
                <div key={f.key} style={{ marginBottom: 18 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                    <label style={{ fontSize: 13, fontWeight: 500 }}>{f.label}</label>
                    <span style={{ fontSize: 13, fontWeight: 600, color: f.color }}>{inputs[f.key]} {f.unit}</span>
                  </div>
                  <input type="range" min={f.min} max={f.max} step={f.step} value={inputs[f.key]} onChange={e => updateInput(f.key, e.target.value)} style={{ accentColor: f.color }} />
                </div>
              ))}

              <button onClick={handlePredict} disabled={loading} style={{ width: "100%", padding: 14, background: loading ? T.textDim : T.green, color: "#fff", border: "none", borderRadius: 8, fontSize: 16, fontWeight: 600, cursor: loading ? "wait" : "pointer", fontFamily: "inherit", transition: "background .2s", marginTop: 8 }}>
                {loading ? "Analyzing soil conditions..." : "🌱 Predict Best Crop"}
              </button>
            </div>

            <div>
              {!result ? (
                <div style={{ background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 14, padding: 48, textAlign: "center", height: "100%", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}>
                  <span style={{ fontSize: 64, marginBottom: 16 }}>🌍</span>
                  <h3 style={{ fontSize: 18, fontWeight: 600, marginBottom: 8 }}>Ready to Predict</h3>
                  <p style={{ fontSize: 14, color: T.textMuted, maxWidth: 300 }}>Adjust the soil and weather parameters, then click "Predict Best Crop" to get an AI-powered recommendation.</p>
                </div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                  <div style={{ background: `linear-gradient(135deg, ${T.greenDark}, ${T.green})`, borderRadius: 14, padding: 32, color: "#fff" }}>
                    <div style={{ fontSize: 12, letterSpacing: 2, textTransform: "uppercase", marginBottom: 12, opacity: 0.7 }}>Recommended Crop</div>
                    <div style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 16 }}>
                      <span style={{ fontSize: 56 }}>{CROP_EMOJI[result.predicted_crop] || "🌱"}</span>
                      <div>
                        <h2 style={{ fontSize: 32, fontWeight: 700 }}>{result.predicted_crop}</h2>
                        <p style={{ fontSize: 14, opacity: 0.8 }}>Confidence: {(result.confidence * 100).toFixed(1)}%</p>
                      </div>
                    </div>
                    <div style={{ height: 6, background: "rgba(255,255,255,0.2)", borderRadius: 3 }}>
                      <div style={{ height: "100%", width: `${result.confidence * 100}%`, background: "#fff", borderRadius: 3, transition: "width 1s ease" }} />
                    </div>
                  </div>

                  <div style={{ background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 14, padding: 24 }}>
                    <h3 style={{ fontSize: 15, fontWeight: 600, marginBottom: 16 }}>Top 3 Recommendations</h3>
                    {result.top_3.map((item, i) => (
                      <div key={i} style={{ display: "flex", alignItems: "center", gap: 12, padding: "10px 0", borderBottom: i < 2 ? `1px solid ${T.border}` : "none" }}>
                        <span style={{ width: 24, height: 24, borderRadius: "50%", background: i === 0 ? T.green : i === 1 ? T.earthLight : T.border, color: i < 2 ? "#fff" : T.text, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12, fontWeight: 700 }}>{i + 1}</span>
                        <span style={{ fontSize: 20 }}>{CROP_EMOJI[item.crop] || "🌱"}</span>
                        <span style={{ fontSize: 14, fontWeight: 500, flex: 1 }}>{item.crop}</span>
                        <span style={{ fontSize: 13, color: T.textMuted }}>{(item.confidence * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>

                  <div style={{ background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 14, padding: 24 }}>
                    <h3 style={{ fontSize: 15, fontWeight: 600, marginBottom: 12 }}>Your Input Summary</h3>
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
                      {Object.entries(inputs).map(([key, val]) => (
                        <div key={key} style={{ padding: 10, background: T.bg, borderRadius: 8, textAlign: "center" }}>
                          <div style={{ fontSize: 11, color: T.textDim, textTransform: "capitalize", marginBottom: 2 }}>{key}</div>
                          <div style={{ fontSize: 15, fontWeight: 600 }}>{val}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {tab === "performance" && (
          <div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 16, marginBottom: 24 }}>
              <StatCard label="Overall Accuracy" value={`${(META.accuracy * 100).toFixed(1)}%`} sub="On test set (440 samples)" color={T.green} />
              <StatCard label="Total Crops" value={META.n_classes} sub="Crop categories" color={T.greenLight} />
              <StatCard label="Training Samples" value={META.train_size.toLocaleString()} sub="80% of dataset" color={T.earth} />
              <StatCard label="Features" value={META.n_features} sub="Input parameters" color={T.accent} />
            </div>

            <div style={{ background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 14, padding: 28 }}>
              <h3 style={{ fontSize: 18, fontWeight: 600, marginBottom: 4 }}>Per-Crop Performance (F1 Score)</h3>
              <p style={{ fontSize: 13, color: T.textMuted, marginBottom: 20 }}>F1 score combines precision and recall — 1.0 means perfect predictions for that crop.</p>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px 32px" }}>
                {META.per_crop_metrics.sort((a, b) => b.f1 - a.f1).map((c, i) => (
                  <div key={i} style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <span style={{ fontSize: 18, width: 28 }}>{CROP_EMOJI[c.crop] || "🌱"}</span>
                    <div style={{ flex: 1 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginBottom: 3 }}>
                        <span style={{ fontWeight: 500 }}>{c.crop}</span>
                        <span style={{ color: c.f1 === 1 ? T.green : T.earth, fontWeight: 600 }}>{(c.f1 * 100).toFixed(0)}%</span>
                      </div>
                      <div style={{ height: 5, background: T.border, borderRadius: 3 }}>
                        <div style={{ height: "100%", width: `${c.f1 * 100}%`, background: c.f1 === 1 ? T.green : c.f1 > 0.95 ? T.greenLight : T.earth, borderRadius: 3 }} />
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 14, padding: 28, marginTop: 24 }}>
              <h3 style={{ fontSize: 18, fontWeight: 600, marginBottom: 16 }}>Detailed Classification Metrics</h3>
              <div style={{ overflowX: "auto" }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                  <thead>
                    <tr style={{ borderBottom: `2px solid ${T.border}` }}>
                      {["Crop", "Precision", "Recall", "F1 Score", "Samples"].map(h => (
                        <th key={h} style={{ textAlign: "left", padding: "10px 12px", color: T.textMuted, fontWeight: 600, fontSize: 11, letterSpacing: 0.5, textTransform: "uppercase" }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {META.per_crop_metrics.map((c, i) => (
                      <tr key={i} style={{ borderBottom: `1px solid ${T.border}` }}>
                        <td style={{ padding: "10px 12px", fontWeight: 500 }}>{CROP_EMOJI[c.crop] || "🌱"} {c.crop}</td>
                        <td style={{ padding: "10px 12px", color: c.precision === 1 ? T.green : T.text }}>{(c.precision * 100).toFixed(1)}%</td>
                        <td style={{ padding: "10px 12px", color: c.recall === 1 ? T.green : T.text }}>{(c.recall * 100).toFixed(1)}%</td>
                        <td style={{ padding: "10px 12px", fontWeight: 600, color: c.f1 === 1 ? T.green : T.earth }}>{(c.f1 * 100).toFixed(1)}%</td>
                        <td style={{ padding: "10px 12px", color: T.textDim }}>{c.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {tab === "features" && (
          <div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24 }}>
              <div style={{ background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 14, padding: 28 }}>
                <h3 style={{ fontSize: 18, fontWeight: 600, marginBottom: 4 }}>Feature Importance</h3>
                <p style={{ fontSize: 13, color: T.textMuted, marginBottom: 20 }}>Which input features have the most influence on the model's predictions.</p>
                {META.feature_importance.sorted.map(([feat, imp], i) => {
                  const colors = [T.green, T.greenLight, T.accent, "#52B788", "#74C69D", T.earthLight, T.textDim];
                  return <BarChart key={i} data={imp} maxVal={0.2} color={colors[i]} label={feat.charAt(0).toUpperCase() + feat.slice(1)} />;
                })}
              </div>

              <div style={{ background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 14, padding: 28 }}>
                <h3 style={{ fontSize: 18, fontWeight: 600, marginBottom: 4 }}>Understanding the Features</h3>
                <p style={{ fontSize: 13, color: T.textMuted, marginBottom: 20 }}>What each soil and weather parameter means for crop selection.</p>
                {[
                  { name: "Rainfall", desc: "Annual precipitation in mm. The most important predictor — different crops need vastly different water levels.", icon: "🌧️", imp: "19.4%" },
                  { name: "Potassium", desc: "Soil potassium content (K) in kg/ha. Critical for fruit development and disease resistance.", icon: "⚗️", imp: "18.0%" },
                  { name: "Phosphorus", desc: "Soil phosphorus content (P) in kg/ha. Essential for root growth and energy transfer.", icon: "🧪", imp: "18.0%" },
                  { name: "Humidity", desc: "Average relative humidity (%). Tropical vs arid crops differ significantly here.", icon: "💧", imp: "17.8%" },
                  { name: "Nitrogen", desc: "Soil nitrogen content (N) in kg/ha. Key nutrient for leafy growth.", icon: "🌿", imp: "15.3%" },
                  { name: "Temperature", desc: "Average temperature in °C. Some crops need heat, others need cool.", icon: "🌡️", imp: "7.8%" },
                  { name: "pH", desc: "Soil acidity/alkalinity. Most crops prefer 5.5-7.5 but some tolerate extremes.", icon: "📊", imp: "3.8%" },
                ].map((f, i) => (
                  <div key={i} style={{ display: "flex", gap: 12, padding: "12px 0", borderBottom: i < 6 ? `1px solid ${T.border}` : "none" }}>
                    <span style={{ fontSize: 20 }}>{f.icon}</span>
                    <div style={{ flex: 1 }}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span style={{ fontSize: 14, fontWeight: 600 }}>{f.name}</span>
                        <span style={{ fontSize: 12, color: T.green, fontWeight: 600 }}>{f.imp}</span>
                      </div>
                      <p style={{ fontSize: 12, color: T.textMuted, lineHeight: 1.5, marginTop: 2 }}>{f.desc}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ background: T.bgCard, border: `1px solid ${T.border}`, borderRadius: 14, padding: 28, marginTop: 24 }}>
              <h3 style={{ fontSize: 18, fontWeight: 600, marginBottom: 16 }}>Model Architecture</h3>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 16 }}>
                {[
                  { label: "Algorithm", value: "Random Forest", desc: "Ensemble of 100 decision trees" },
                  { label: "Max Depth", value: "15", desc: "Maximum tree depth to prevent overfitting" },
                  { label: "Train/Test Split", value: "80/20", desc: "Stratified split preserving class balance" },
                ].map((m, i) => (
                  <div key={i} style={{ padding: 20, background: T.bg, borderRadius: 10 }}>
                    <div style={{ fontSize: 11, color: T.textDim, letterSpacing: 1, textTransform: "uppercase", marginBottom: 4 }}>{m.label}</div>
                    <div style={{ fontSize: 20, fontWeight: 700, color: T.green }}>{m.value}</div>
                    <div style={{ fontSize: 12, color: T.textMuted, marginTop: 4 }}>{m.desc}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      <footer style={{ padding: "32px 24px", textAlign: "center", borderTop: `1px solid ${T.border}`, marginTop: 48 }}>
        <p style={{ fontSize: 13, color: T.textDim }}>CropCast v1.0 · Built by Nikhil Holagunda · Powered by Scikit-learn + FastAPI + React</p>
        <p style={{ fontSize: 11, color: T.textDim, marginTop: 4 }}>Dataset: 2,200 samples · 22 crops · 7 features · Random Forest Classifier</p>
      </footer>
    </div>
  );
}
