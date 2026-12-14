"""Belief-geometry figures: a 2-D simplex for single 3-state processes, otherwise one rotatable
3-D panel per component showing its cone w_n eta_n."""
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

TRI = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
EYE = dict(x=1.45, y=1.15, z=0.85)
COMP_RGB = np.array([[0.2, 0.35, 0.75], [0.8, 0.3, 0.35], [0.2, 0.6, 0.3], [0.6, 0.4, 0.1]])


def to_tri(p):
    return np.asarray(p) @ TRI


def rgb_strings(rgb):
    rgb = np.clip(np.asarray(rgb), 0, 1)
    return [f"rgb({int(255 * r)},{int(255 * g)},{int(255 * b)})" for r, g, b in rgb]


def belief_colors(b):
    """Belief as RGB: first three coordinates, rescaled per channel (zero-padded if fewer)."""
    b = np.asarray(b)[:, :3]
    if b.shape[1] < 3:
        b = np.pad(b, ((0, 0), (0, 3 - b.shape[1])))
    lo, hi = b.min(0), b.max(0)
    return np.clip((b - lo) / (hi - lo + 1e-12), 0, 1)


def subsample(n, n_max, seed=0):
    return np.sort(np.random.default_rng(seed).choice(n, n_max, replace=False)) if n > n_max else np.arange(n)


def camera_eye(angle_degrees, z=0.85, radius=1.85):
    """Plotly camera position rotated by angle_degrees around the z-axis."""
    theta = np.radians(angle_degrees)
    return dict(x=round(radius * np.cos(theta), 3), y=round(radius * np.sin(theta), 3), z=z)


def hide_scene_axes(fig):
    """Remove grids, axis lines and labels from every 3-D scene (for exported figures)."""
    off = dict(visible=False, showgrid=False, zeroline=False, showticklabels=False, showbackground=False, title="")
    for key in fig.layout.to_plotly_json():
        if key.startswith("scene"):
            fig.layout[key].update(xaxis=off, yaxis=off, zaxis=off)
    return fig


def _marker(color, idx, size, showscale, cbar_title, cmin=0, cmax=None, colorscale="Viridis"):
    color = np.asarray(color)
    if color.ndim == 2:
        return dict(size=size, color=rgb_strings(color[idx]))
    c = color[idx]
    return dict(size=size, color=c, colorscale=colorscale, cmin=cmin, cmax=(cmax if cmax is not None else float(c.max())),
                showscale=showscale, colorbar=dict(title=cbar_title, len=0.6))


def _wireframe(k):
    """Edges of the unit simplex for a k-state block (k = 2 or 3), plus dashed rays from the origin."""
    C = np.eye(3)[:k]
    edge = C[list(range(k)) + [0]] if k == 3 else C
    out = [go.Scatter3d(x=edge[:, 0], y=edge[:, 1], z=edge[:, 2], mode="lines", line=dict(color="gray", width=3),
                        showlegend=False, hoverinfo="skip")]
    for i in range(k):
        out.append(go.Scatter3d(x=[0, C[i, 0]], y=[0, C[i, 1]], z=[0, C[i, 2]], mode="lines",
                                line=dict(color="lightgray", width=2, dash="dash"), showlegend=False, hoverinfo="skip"))
    return out


def scatter3d_figure(panels, n_max=20000, size=1.5, height=480, seed=0, cbar_title=""):
    """panels: list of (points [N, 3], colours, title)."""
    fig = make_subplots(rows=1, cols=len(panels), specs=[[{"type": "scene"}] * len(panels)],
                        subplot_titles=[p[2] for p in panels], horizontal_spacing=0.02)
    for j, (P, col, _) in enumerate(panels):
        idx = subsample(len(P), n_max, seed)
        col = np.asarray(col)
        mk = dict(size=size, color=rgb_strings(col[idx])) if col.ndim == 2 else \
            dict(size=size, color=col[idx], colorscale="Viridis", showscale=(j == len(panels) - 1),
                 colorbar=dict(title=cbar_title, len=0.6))
        fig.add_trace(go.Scatter3d(x=P[idx, 0], y=P[idx, 1], z=P[idx, 2], mode="markers", marker=mk,
                                   hoverinfo="skip", showlegend=False), row=1, col=j + 1)
    fig.update_scenes(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3", aspectmode="data", camera=dict(eye=EYE))
    fig.update_layout(height=height, width=520 * len(panels), margin=dict(l=0, r=0, t=40, b=0))
    return fig


class BeliefPlotter:
    """Draws rows of points in belief space ([N, S] arrays) in the view that suits the process.

    reference: [N, S] beliefs used to fix the PCA axes of components with more than 3 states,
        so every figure of that component shares the same axes.
    color / cbar / cmax: default colouring when a call passes none (must match reference rows).
    view: "auto" (2-D simplex for a single 3-state process, cones otherwise) or "cone".
    """

    def __init__(self, proc, reference, color=None, cbar="", cmax=None, view="auto"):
        self.proc, self.color, self.cbar, self.cmax = proc, color, cbar, cmax
        self.view = "simplex" if (view == "auto" and proc.N == 1 and proc.k[0] == 3) else "cone"
        self._pca = {n: PCA(3).fit(reference[:, b]) for n, b in enumerate(proc.blocks) if proc.k[n] > 3}

    def block_coords(self, P, n):
        """3-D coordinates of component n's block: raw (zero-padded) for <= 3 states, else PCA."""
        Q = np.asarray(P)[:, self.proc.blocks[n]]
        if n in self._pca:
            return self._pca[n].transform(Q)
        return np.pad(Q, ((0, 0), (0, 3 - Q.shape[1])))

    def cones(self, rows, color=None, row_titles=None, cmax=None, cbar_title=None, n_max=15000, size=1.5,
              row_height=430, seed=0, rng=None, eye=None):
        proc = self.proc
        color = self.color if color is None else color
        cbar_title = self.cbar if cbar_title is None else cbar_title
        cmax = self.cmax if cmax is None else cmax
        row_titles = row_titles or [""] * len(rows)
        idx = subsample(len(rows[0]), n_max, seed)
        titles = [f"{rt or ''} — {proc.names[c]}" + (":  w·η" if proc.is_mix else "") for rt in row_titles for c in range(proc.N)]
        fig = make_subplots(rows=len(rows), cols=proc.N, specs=[[{"type": "scene"}] * proc.N] * len(rows),
                            subplot_titles=titles, vertical_spacing=0.04, horizontal_spacing=0.02)
        coords = [[self.block_coords(P[idx], c) for c in range(proc.N)] for P in rows]
        row_rng = []
        for row in coords:  # unit-simplex range, widened if points leave it (e.g. constrained beliefs)
            allv = np.concatenate([Q.ravel() for Q in row])
            row_rng.append(rng or (min(-0.05, float(np.percentile(allv, 0.5))), max(1.05, float(np.percentile(allv, 99.5)))))
        for r in range(len(rows)):
            for c in range(proc.N):
                Q = coords[r][c]
                fig.add_trace(go.Scatter3d(x=Q[:, 0], y=Q[:, 1], z=Q[:, 2], mode="markers", hoverinfo="skip", showlegend=False,
                                           marker=_marker(color, idx, size, r == 0 and c == proc.N - 1, cbar_title, cmax=cmax)),
                              row=r + 1, col=c + 1)
                if proc.k[c] <= 3:
                    for t in _wireframe(proc.k[c]):
                        fig.add_trace(t, row=r + 1, col=c + 1)
        eye = eye or EYE
        if all(k <= 3 for k in proc.k):
            fig.update_scenes(xaxis_title="S₁", yaxis_title="S₂", zaxis_title="S₃", aspectmode="cube", camera=dict(eye=eye))
            for r in range(len(rows)):
                for c in range(proc.N):
                    j = r * proc.N + c + 1
                    fig.layout["scene" + ("" if j == 1 else str(j))].update(
                        xaxis_range=row_rng[r], yaxis_range=row_rng[r], zaxis_range=row_rng[r])
        else:
            fig.update_scenes(aspectmode="data", camera=dict(eye=eye))
        fig.update_layout(height=row_height * len(rows), width=max(520, 500 * proc.N), margin=dict(l=0, r=0, t=40, b=0))
        return fig

    def simplex(self, rows, color=None, row_titles=None, cmax=None, n_max=40000, size=0.4, seed=0):
        color = np.asarray(self.color if color is None else color)
        cmax = self.cmax if cmax is None else cmax
        row_titles = row_titles or [""] * len(rows)
        idx = subsample(len(rows[0]), n_max, seed)
        fig, axes = plt.subplots(1, len(rows), figsize=(5 * len(rows), 4.8), squeeze=False)
        for ax, P, title in zip(axes[0], rows, row_titles):
            ax.scatter(*to_tri(P[idx][:, :3]).T, s=size, c=color[idx], cmap="viridis", vmin=0 if color.ndim == 1 else None,
                       vmax=cmax if color.ndim == 1 else None, linewidths=0)
            for i in range(3):
                ax.plot(*TRI[[i, (i + 1) % 3]].T, "k-", lw=0.5)
            ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)
        plt.tight_layout()
        return fig

    def show(self, rows, color=None, row_titles=None, **kw):
        """Draw in the default view and display it."""
        if self.view == "simplex":
            self.simplex(rows, color, row_titles, **{k: v for k, v in kw.items() if k in ("n_max", "seed", "cmax", "size")})
            plt.show()
        else:
            self.cones(rows, color, row_titles, **kw).show()
