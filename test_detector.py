"""PHASE-AWARE OPTIMIZER — тест без обучения.
Проверяем может ли детектор фаз отличить transient от steady.
Синтетика: SGD на quadratic bowl с периодическими "толчками" (имитация phase shift).
Измеряем: градиентную дисперсию, кластеризацию, детекцию перехода.
"""
import torch, json, math

torch.manual_seed(42)
device = 'cuda'

# ── Синтетическая задача: quadratic bowl с phase shifts ──
D = 128
x = torch.randn(D, device=device) * 5.0  # далеко от оптимума
x_opt = torch.zeros(D, device=device)
A = torch.randn(D, D, device=device) * 0.1
A = A.T @ A + torch.eye(D, device=device) * 0.1  # PSD

def loss_fn(x):
    diff = x - x_opt
    return 0.5 * (diff @ A @ diff)

def get_grad(x):
    return (A @ (x - x_opt)).detach()

LR = 0.1
BETA = 0.9
STEPS = 500

print("PHASE-AWARE DETECTOR — synthetic test")
print(f"  D={D}, steps={STEPS}, LR={LR}")
print(f"\n  Phase shifts: t=100 (small push), t=250 (medium), t=400 (big)")
print(f"  Expected: detector finds high variance at shifts, low at steady\n")

# ── Фаза 1: Transient (learning) ──
# Tracking
grad_norms = []
grad_variances = []
phase_signal = []  # детектор: high → transient, low → steady
losses = []

# Running stats для детектора
ema_grad = torch.zeros(D, device=device)
ema_grad_sq = torch.zeros(D, device=device)
ema_variance = 0.0

for step in range(STEPS):
    g = get_grad(x)
    
    # Phase shifts (имитация смены данных/архитектуры)
    if step == 100:
        x += torch.randn(D, device=device) * 2.0  # небольшой толчок
    if step == 250:
        x += torch.randn(D, device=device) * 5.0  # средний
    if step == 400:
        x += torch.randn(D, device=device) * 10.0  # большой
    
    # Детектор фаз:
    # transient = высокая variance(∇f) и большой угол между ∇f и EMA(∇f)
    ema_grad.mul_(BETA).add_(g, alpha=1-BETA)
    ema_grad_sq.mul_(BETA).addcmul_(g, g, value=1-BETA)
    
    # Дисперсия градиента (адаптивная)
    variance = (ema_grad_sq - ema_grad.pow(2)).clamp(min=0).mean().item()
    
    # Cos между градиентом и его EMA (резкие повороты = transient)
    cos_sim = torch.nn.functional.cosine_similarity(g.flatten(), ema_grad.flatten(), dim=0).item()
    
    # Сигнал фазы: высокая дисперсия + низкий cos → transient
    phase = variance / (abs(cos_sim) + 1e-8)
    
    # SGD update
    x -= LR * g
    
    grad_norms.append(g.norm().item())
    grad_variances.append(variance)
    phase_signal.append(math.log10(phase + 1))
    losses.append(loss_fn(x).item())

# ── Анализ ──
# Находим пики phase_signal (transient) и долины (steady)
phase_tensor = torch.tensor(phase_signal)
peaks = []
for t in [100, 250, 400]:
    window = phase_tensor[max(0,t-10):min(STEPS,t+10)]
    peak_val = window.max().item()
    baseline = phase_tensor[max(0,t-30):t-15].mean().item() if t > 30 else phase_tensor[:10].mean().item()
    detected = peak_val > baseline * 2.0  # в 2× выше baseline
    peaks.append({'step': t, 'peak': round(peak_val,2), 'baseline': round(baseline,2), 
                  'detected': detected, 'ratio': round(peak_val/baseline, 1)})
    print(f"  Shift t={t}: peak={peak_val:.2f} baseline={baseline:.2f} "
          f"ratio={peak_val/baseline:.1f}× → {'✅ DETECTED' if detected else '❌ missed'}")

# ── Статистика steady-фазы (последние 50 шагов) ──
steady_var = sum(grad_variances[-50:]) / 50
steady_phase = sum(phase_signal[-50:]) / 50
print(f"\n  Steady state (last 50): variance={steady_var:.6f}, phase_signal={steady_phase:.2f}")

# Сравнение transient vs steady
transient_var = sum(grad_variances[80:120]) / 40  # вокруг первого shift
print(f"  Transient (around t=100): variance={transient_var:.6f}")
print(f"  Ratio transient/steady: {transient_var/steady_var:.1f}×")

# ── Итог ──
detected_count = sum(1 for p in peaks if p['detected'])
print(f"\n{'='*50}")
print(f"ИТОГ: детектировано {detected_count}/3 фазовых переходов")
if detected_count >= 2:
    print("✅ Phase-Aware Detector РАБОТАЕТ на синтетике")
    print("   → Можно интегрировать в GSOv3c / AdamW как авто-scheduler")
else:
    print("❌ Детектор не различает фазы — нужен другой сигнал")

results = {
    'shifts': peaks,
    'detected': detected_count,
    'steady_variance': round(steady_var, 6),
    'transient_variance': round(transient_var, 6),
    'ratio': round(transient_var/steady_var, 1),
    'final_loss': round(losses[-1], 4),
}
with open('test_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n  Сохранено: test_results.json")
