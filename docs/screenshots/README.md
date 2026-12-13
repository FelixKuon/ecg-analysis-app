# Bildschirmfotos

Synthetische Aufnahme (`tests/synth.py:write_easi_rot`, 3 min, Herzschleife kippt mit 6/min um ±8°), keine Messdaten.
Erzeugt in der Cloud (Linux, offscreen, Ersatzschrift statt SF Pro, WebGL per SwiftShader) mit

```bash
python -m ecg_breathing_app synth.txt --smoke out --shots        # 01-11
python -m ecg_breathing_app synth.txt --smoke out --theme dunkel  # Farbschema beim Start
```

Aussehen auf macOS/Windows (Systemschrift, Retina) weicht ab.
