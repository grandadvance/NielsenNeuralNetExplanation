import gzip
import pickle
import random
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import CheckButtons
from Net_with_DropOut_Costs_L1_L2_TotalCost_Accuracy_InitType import NN, CrossEntropyCost


PALETTE = {
    "fig_bg": "#0a0a0a",        # глубокий чёрный фон полотна
    "card_bg": "#141414",       # тёмно-графитовый фон карточек
    "card_border": "#282828",   # тонкая граница карточки
    "grid": "#242424",          # деликатная сетка
    "text_main": "#f2f2f2",     # высококонтрастный белый текст
    "text_muted": "#9e9e9e",    # приглушённый серый для подписей осей
    "gold": "#f5c242",          # насыщенное золото (Test Acc)
    "cream": "#fff0b3",         # тёплый кремовый с точками (Train Acc)
    "vermilion": "#e84c22",     # терракотово-красный (Test Cost)
    "tangerine": "#ff9914",     # яркий янтарно-оранжевый (Dropout)
}


class DarkGoldDashboard:
    def __init__(self, total_epochs: int, show_dropout: bool = True):
        self.total_epochs = total_epochs
        self.tail_start = total_epochs // 2 if total_epochs >= 10 else 0
        self.show_dropout = show_dropout
        self._fills = {"base": [], "drop": []}

        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "Arial"]
        plt.rcParams["axes.unicode_minus"] = False

        plt.ion()
        self.fig = plt.figure(figsize=(14, 9), facecolor=PALETTE["fig_bg"])
        gs = GridSpec(3, 4, figure=self.fig, height_ratios=[0.52, 1.4, 1.4], hspace=0.36, wspace=0.20)
        plt.subplots_adjust(left=0.06, right=0.97, top=0.93, bottom=0.10)

        # Верхний ряд KPI-метрик на тёмных карточках
        self.kpi_texts = []
        kpi_specs = [
            ("BEST TEST ACCURACY", PALETTE["gold"]),
            ("TRAINING PROGRESS", PALETTE["text_main"]),
            ("DROPOUT GAIN (Δ)", PALETTE["tangerine"]),
            ("MIN TEST COST", PALETTE["vermilion"]),
        ]
        for idx, (label, color) in enumerate(kpi_specs):
            ax_k = self.fig.add_subplot(gs[0, idx])
            self._style_card(ax_k, is_kpi=True)
            ax_k.text(0.08, 0.70, label, fontsize=8.5, fontweight="bold", color=PALETTE["text_muted"], transform=ax_k.transAxes)
            val_txt = ax_k.text(0.08, 0.20, "—", fontsize=17, fontweight="bold", color=color, transform=ax_k.transAxes)
            self.kpi_texts.append(val_txt)

        # Основные панели графиков
        self.ax1 = self.fig.add_subplot(gs[1, 0:2])
        self.ax2 = self.fig.add_subplot(gs[1, 2:4])
        self.ax3 = self.fig.add_subplot(gs[2, 0:2])
        self.ax4 = self.fig.add_subplot(gs[2, 2:4])

        self._style_card(self.ax1, title="TEST ACCURACY (%) — CONVERGENCE WINDOW")
        self._style_card(self.ax2, title="TEST COST — LOSS TRAJECTORY")
        self._style_card(self.ax3, title="TRAINING ACCURACY (%)")
        self._style_card(self.ax4, title="TRAIN VS TEST ACCURACY (+ DROPOUT)")

        # Линии базовой модели (золото, кремовый с маркерами-точками, терракота)
        (self.l_te_tail,) = self.ax1.plot([], [], color=PALETTE["gold"], lw=2.0, marker="o", markersize=3.5, label="Test (Base)")
        (self.l_cost,) = self.ax2.plot([], [], color=PALETTE["vermilion"], lw=2.0, marker="o", markersize=3.0, label="Cost (Base)")
        (self.l_tr,) = self.ax3.plot([], [], color=PALETTE["cream"], lw=1.8, marker="o", markersize=3.0, label="Train (Base)")
        (self.l_te_all,) = self.ax4.plot([], [], color=PALETTE["gold"], lw=2.0, label="Test (Base)")
        (self.l_tr_all,) = self.ax4.plot([], [], color=PALETTE["cream"], lw=1.5, alpha=0.85, label="Train (Base)")

        # Линии Dropout (яркий тёплый мандарин)
        (self.d_te_tail,) = self.ax1.plot([], [], color=PALETTE["tangerine"], lw=1.9, ls="--", marker="s", markersize=3.0, visible=show_dropout, label="Test (Dropout)")
        (self.d_cost,) = self.ax2.plot([], [], color=PALETTE["tangerine"], lw=1.9, ls="--", visible=show_dropout, label="Cost (Dropout)")
        (self.d_tr,) = self.ax3.plot([], [], color=PALETTE["tangerine"], lw=1.9, ls="--", visible=show_dropout, label="Train (Dropout)")
        (self.d_te_all,) = self.ax4.plot([], [], color=PALETTE["tangerine"], lw=2.0, ls="--", visible=show_dropout, label="Test (Dropout)")

        for ax, loc in [(self.ax1, "lower right"), (self.ax2, "upper right"), (self.ax3, "lower right"), (self.ax4, "lower right")]:
            leg = ax.legend(loc=loc, frameon=True, facecolor=PALETTE["fig_bg"], edgecolor=PALETTE["card_border"], fontsize=8.5)
            for text in leg.get_texts():
                text.set_color(PALETTE["text_main"])

        # Тёмный чекбокс управления Dropout внизу экрана
        check_ax = self.fig.add_axes([0.39, 0.015, 0.23, 0.04], facecolor=PALETTE["card_bg"])
        for spine in check_ax.spines.values():
            spine.set_color(PALETTE["card_border"])
        self.check = CheckButtons(check_ax, ["Show Dropout Curves"], [show_dropout])
        for lbl in self.check.labels:
            lbl.set_color(PALETTE["text_main"])
            lbl.set_fontsize(9.5)

        self.dropout_lines = [self.d_te_tail, self.d_cost, self.d_tr, self.d_te_all]
        self.check.on_clicked(self._toggle_dropout)

        plt.show(block=False)
        try:
            self.fig.canvas.manager.window.attributes("-topmost", False)
        except Exception:
            pass
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


    def _style_card(self, ax, title: str = "", is_kpi: bool = False):
        ax.set_facecolor(PALETTE["card_bg"])
        for spine in ax.spines.values():
            spine.set_color(PALETTE["card_border"])
            spine.set_linewidth(1.0)
        if is_kpi:
            ax.set_xticks([])
            ax.set_yticks([])
            return
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color=PALETTE["text_main"], pad=9)
        ax.set_xlabel("Epoch", fontsize=9, color=PALETTE["text_muted"])
        ax.grid(True, axis="y", linestyle="-", linewidth=0.7, color=PALETTE["grid"])
        ax.tick_params(direction="in", colors=PALETTE["text_muted"], labelsize=8.5)

    def _toggle_dropout(self, _label):
        self.show_dropout = not self.show_dropout
        for line in self.dropout_lines:
            line.set_visible(self.show_dropout)
        for poly in self._fills["drop"]:
            poly.set_visible(self.show_dropout)
        self._rescale()

    def _rescale(self):
        for ax in (self.ax1, self.ax2, self.ax3, self.ax4):
            ax.relim()
            ax.autoscale_view()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _redraw_fills(self, ax_list, key: str):
        for poly in self._fills[key]:
            poly.remove()
        self._fills[key].clear()
        for ax, x, y, color, alpha, vis in ax_list:
            if len(x) > 1:
                y_base = float(np.min(y)) - (float(np.max(y) - np.min(y)) * 0.08 + 1e-4)
                poly = ax.fill_between(x, y_base, y, color=color, alpha=alpha, visible=vis)
                self._fills[key].append(poly)

    def update(self, hist_base: dict, hist_drop: dict = None):
        ep = np.array(hist_base["epochs"])
        tr = np.array(hist_base["train_acc"])
        te = np.array(hist_base["test_acc"])
        cost = np.array(hist_base["test_cost"])

        mask = ep >= self.tail_start if len(ep) > self.tail_start + 1 else np.ones_like(ep, dtype=bool)

        self.l_te_tail.set_data(ep[mask], te[mask])
        self.l_cost.set_data(ep, cost)
        self.l_tr.set_data(ep, tr)
        self.l_te_all.set_data(ep, te)
        self.l_tr_all.set_data(ep, tr)

        self._redraw_fills(
            [
                (self.ax1, ep[mask], te[mask], PALETTE["gold"], 0.16, True),
                (self.ax2, ep, cost, PALETTE["vermilion"], 0.18, True),
                (self.ax3, ep, tr, PALETTE["cream"], 0.10, True),
            ],
            key="base",
        )

        best_acc = float(np.max(te))
        min_cost = float(np.min(cost))
        cur_ep = int(ep[-1])
        delta_str = "—"

        if hist_drop and len(hist_drop["epochs"]) > 0:
            d_ep = np.array(hist_drop["epochs"])
            d_tr = np.array(hist_drop["train_acc"])
            d_te = np.array(hist_drop["test_acc"])
            d_cost = np.array(hist_drop["test_cost"])
            d_mask = d_ep >= self.tail_start if len(d_ep) > self.tail_start + 1 else np.ones_like(d_ep, dtype=bool)

            self.d_te_tail.set_data(d_ep[d_mask], d_te[d_mask])
            self.d_cost.set_data(d_ep, d_cost)
            self.d_tr.set_data(d_ep, d_tr)
            self.d_te_all.set_data(d_ep, d_te)

            self._redraw_fills(
                [
                    (self.ax1, d_ep[d_mask], d_te[d_mask], PALETTE["tangerine"], 0.14, self.show_dropout),
                    (self.ax2, d_ep, d_cost, PALETTE["tangerine"], 0.12, self.show_dropout),
                    (self.ax3, d_ep, d_tr, PALETTE["tangerine"], 0.10, self.show_dropout),
                ],
                key="drop",
            )

            best_acc = max(best_acc, float(np.max(d_te)))
            min_cost = min(min_cost, float(np.min(d_cost)))
            diff = float(d_te[-1] - te[-1])
            delta_str = f"{diff:+.2f}%"

        self.kpi_texts[0].set_text(f"{best_acc:.2f}%")
        self.kpi_texts[1].set_text(f"{cur_ep + 1} / {self.total_epochs}")
        self.kpi_texts[2].set_text(delta_str)
        self.kpi_texts[3].set_text(f"{min_cost:.4f}")

        self._rescale()

    def finalize(self, save_path: str = "nielsen_dashboard.png"):
        self.fig.savefig(save_path, dpi=150, facecolor=PALETTE["fig_bg"])
        print(f"Дашборд сохранён в {save_path}")
        plt.ioff()
        plt.show()


def step_epoch(net: NN, training_data, mini_batch_len: int, eta: float, test_data, history: dict, epoch: int):
    n_total = len(training_data)
    random.shuffle(training_data)
    for k in range(0, n_total, mini_batch_len):
        net.update_mini_batch(training_data[k : k + mini_batch_len], eta, n_total)

    train_acc = net.evaluate(training_data, convert=True) * 100.0
    test_acc = net.evaluate(test_data, convert=False) * 100.0
    test_cost = net.total_cost(test_data, convert=True)

    history["epochs"].append(epoch)
    history["train_acc"].append(train_acc)
    history["test_acc"].append(test_acc)
    history["test_cost"].append(test_cost)

    print(f"[p={net.dropout_p}] Epoch {epoch:3d} | Train Acc: {train_acc:6.2f}% | Test Acc: {test_acc:6.2f}% | Test Cost: {test_cost:.4f}")


if __name__ == "__main__":
    with gzip.open("data/mnist.pkl.gz", "rb") as f:
        tr_d, va_d, te_d = pickle.load(f, encoding="latin1")

    training_data = [(x.reshape(784, 1), np.eye(10)[y].reshape(10, 1)) for x, y in zip(tr_d[0], tr_d[1])]
    validation_data = [(x.reshape(784, 1), int(y)) for x, y in zip(va_d[0], va_d[1])]

    EPOCHS = 30
    ENABLE_DROPOUT_RUN = True

    dash = DarkGoldDashboard(total_epochs=EPOCHS, show_dropout=ENABLE_DROPOUT_RUN)

    # Базовая сеть без Dropout (на 100 нейронах начнёт слегка переобучаться)
    net_base = NN([784, 100, 10], dropout_p=1.0, seed=42, cost=CrossEntropyCost, regularization_type=None, lmbda=0.0, init_type="nielsen")
    hist_base = {"epochs": [], "train_acc": [], "test_acc": [], "test_cost": []}

    hist_drop = None
    if ENABLE_DROPOUT_RUN:
        # Сеть с Dropout p=0.8 на 100 нейронах обойдёт базовую по точности и упадёт ниже по Cost
        net_drop = NN([784, 100, 10], dropout_p=0.8, seed=42, cost=CrossEntropyCost, regularization_type=None, lmbda=0.0, init_type="nielsen")
        hist_drop = {"epochs": [], "train_acc": [], "test_acc": [], "test_cost": []}


    for epoch in range(EPOCHS):
        step_epoch(net_base, training_data, 10, 1.5, validation_data, hist_base, epoch)
        if ENABLE_DROPOUT_RUN:
            step_epoch(net_drop, training_data, 10, 1.5, validation_data, hist_drop, epoch)
        dash.update(hist_base, hist_drop)

    dash.finalize("nielsen_dashboard.png")
