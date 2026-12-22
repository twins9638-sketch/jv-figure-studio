"""Publication-grade Matplotlib renderers for JV Figure Studio."""
import io
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from presets import hex_to_pastel

FONT_FALLBACK_MAP = {
    'Arial':           ('sans-serif', ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans', 'NanumGothic', 'Malgun Gothic']),
    'Helvetica':       ('sans-serif', ['Helvetica', 'Liberation Sans', 'Arial', 'DejaVu Sans', 'NanumGothic', 'Malgun Gothic']),
    'DejaVu Sans':     ('sans-serif', ['DejaVu Sans', 'Liberation Sans', 'NanumGothic', 'Malgun Gothic']),
    'Calibri':         ('sans-serif', ['Calibri', 'Carlito', 'Liberation Sans', 'DejaVu Sans', 'NanumGothic']),
    'Times New Roman': ('serif',      ['Times New Roman', 'Liberation Serif', 'DejaVu Serif', 'NanumMyeongjo', 'Batang']),
    'DejaVu Serif':    ('serif',      ['DejaVu Serif', 'Liberation Serif', 'Times New Roman', 'NanumMyeongjo']),
    'Courier New':     ('monospace',  ['Courier New', 'Liberation Mono', 'DejaVu Sans Mono']),
    'Malgun Gothic':   ('sans-serif', ['Malgun Gothic', 'NanumGothic', 'AppleGothic', 'DejaVu Sans']),
}

LEGEND_LOCATIONS = [
    'upper right',
    'upper left',
    'lower right',
    'lower left',
    'best',
    'center right',
    'center left',
    'upper center',
    'lower center',
    'outside top',
    'outside right',
]


def apply_rc_style(cfg: Dict[str, Any]) -> None:
    """Apply global Matplotlib rcParams from style config dictionary (cross-platform Windows/Linux safe)."""
    font = cfg.get('font_family', 'Arial')
    family_kind, font_list = FONT_FALLBACK_MAP.get(
        font,
        ('sans-serif', [font, 'Liberation Sans', 'DejaVu Sans', 'NanumGothic', 'Malgun Gothic']),
    )

    plt.rcParams.update({
        'font.family': family_kind,
        'font.sans-serif': font_list if family_kind == 'sans-serif' else FONT_FALLBACK_MAP['Arial'][1],
        'font.serif': font_list if family_kind == 'serif' else FONT_FALLBACK_MAP['Times New Roman'][1],
        'font.monospace': font_list if family_kind == 'monospace' else FONT_FALLBACK_MAP['Courier New'][1],
        'font.style': cfg.get('font_style', 'normal'),
        'axes.edgecolor': '#111827',
        'axes.linewidth': float(cfg.get('spine_width', 1.0)),
        'axes.unicode_minus': False,
        'xtick.direction': cfg.get('tick_direction', 'out'),
        'ytick.direction': cfg.get('tick_direction', 'out'),
        'xtick.major.width': float(cfg.get('spine_width', 1.0)) * 0.9,
        'ytick.major.width': float(cfg.get('spine_width', 1.0)) * 0.9,
        'xtick.major.size': float(cfg.get('tick_length', 4.5)),
        'ytick.major.size': float(cfg.get('tick_length', 4.5)),
        'xtick.minor.size': float(cfg.get('tick_length', 4.5)) * 0.55,
        'ytick.minor.size': float(cfg.get('tick_length', 4.5)) * 0.55,
        'grid.color': '#CBD5E1',
        'grid.linestyle': cfg.get('grid_style', '--'),
        'grid.linewidth': 0.65,
        'figure.facecolor': cfg.get('fig_bg', '#FFFFFF'),
        'savefig.facecolor': cfg.get('fig_bg', '#FFFFFF'),
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
    })


def style_axis_frame(ax, cfg: Dict[str, Any], minor_x: bool = False, minor_y: bool = True) -> None:
    """Apply boxed vs open spines, tick direction, minor ticks, tick font weight, and grid."""
    boxed = bool(cfg.get('boxed_spines', False))
    sw = float(cfg.get('spine_width', 1.0))
    for side in ('top', 'right', 'bottom', 'left'):
        ax.spines[side].set_linewidth(sw)
        ax.spines[side].set_color('#111827')
    ax.spines['top'].set_visible(boxed)
    ax.spines['right'].set_visible(boxed)

    tdir = cfg.get('tick_direction', 'out')
    ax.tick_params(
        axis='both',
        which='both',
        direction=tdir,
        top=boxed,
        right=boxed,
        labelsize=float(cfg.get('tick_label_size', 10.0)),
        colors='#111827',
    )

    if cfg.get('tick_bold', False):
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight('bold')

    if cfg.get('minor_ticks', False):
        if minor_y and ax.get_yscale() == 'linear':
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        if minor_x and ax.get_xscale() == 'linear':
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    if cfg.get('show_grid', True):
        ax.grid(True, axis='y', alpha=float(cfg.get('grid_alpha', 0.5)), zorder=1)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def place_legend(
    ax,
    handles=None,
    loc: str = 'upper right',
    fontsize: float = 8.5,
    frameon: bool = True,
    bold: bool = False,
    ncol: int = 1,
    alpha: float = 0.92,
) -> None:
    """Place a styled legend either inside the axes or cleanly outside top/right."""
    prop = {'size': fontsize, 'weight': 'bold' if bold else 'normal'}
    kwargs: Dict[str, Any] = dict(
        frameon=frameon,
        facecolor='white',
        edgecolor='#CBD5E1',
        framealpha=alpha,
        prop=prop,
        ncol=max(1, int(ncol)),
    )
    if handles is not None:
        kwargs['handles'] = handles

    if loc == 'outside top':
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), **kwargs)
    elif loc == 'outside right':
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), **kwargs)
    else:
        ax.legend(loc=loc, **kwargs)


def fig_to_bytes(fig: plt.Figure, fmt: str = 'png', dpi: int = 300) -> bytes:
    """Serialize a Matplotlib figure to PNG, SVG, or PDF bytes."""
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf.read()


def compute_family_blocks(ordered_groups: List[str], family_map: Dict[str, str]) -> List[Tuple[str, float, float]]:
    """Group contiguous x positions (1-based) that share the same molecule family."""
    blocks = []
    if not ordered_groups:
        return blocks
    start = 0
    cur_fam = family_map[ordered_groups[0]]
    for i in range(1, len(ordered_groups)):
        f = family_map[ordered_groups[i]]
        if f != cur_fam:
            blocks.append((cur_fam, start + 0.5, i + 0.5))
            start = i
            cur_fam = f
    blocks.append((cur_fam, start + 0.5, len(ordered_groups) + 0.5))
    return blocks


def render_boxplot_figure(
    df: pd.DataFrame,
    ordered_groups: List[str],
    group_labels: Dict[str, str],
    family_map: Dict[str, str],
    family_colors: Dict[str, str],
    cfg: Dict[str, Any],
    layout: str = '4x1',
    fig_size: Tuple[float, float] = (15.0, 13.0),
    title: str = '',
    xlabel: str = '',
    y_labels: Optional[Dict[str, str]] = None,
    y_limits: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    y_scales: Optional[Dict[str, str]] = None,
    x_padding: float = 0.58,
    show_ohmic_25: bool = False,
    callout_mode: str = 'best_per_family',
    footnote: str = '',
    show_legend: Optional[bool] = None,
    legend_loc: Optional[str] = None,
    legend_panel: str = 'auto',  # 'auto', 'A', 'B', 'C', 'D', 'top'
) -> plt.Figure:
    """Render 4-panel (PCE, Jsc, Voc, FF) publication boxplot figure."""
    apply_rc_style(cfg)

    weight = 'bold' if cfg.get('bold_labels', True) else 'normal'
    title_weight = 'bold' if cfg.get('title_bold', True) else 'normal'
    tick_weight = 'bold' if cfg.get('tick_bold', False) or cfg.get('bold_labels', True) else 'normal'

    if y_labels is None:
        y_labels = {'PCE': 'PCE (%)', 'Jsc': 'Jsc (mA/cm²)', 'Voc': 'Voc (V)', 'FF': 'FF (%)'}
    formats = {'PCE': '{:.2f}%', 'Jsc': '{:.2f}', 'Voc': '{:.3f} V', 'FF': '{:.1f}%'}
    panel_letters = ['A', 'B', 'C', 'D']
    metric_keys = ['PCE', 'Jsc', 'Voc', 'FF']

    if layout == '2x2':
        fig, axes = plt.subplots(2, 2, figsize=fig_size, dpi=150)
        axes_flat = axes.flatten()
    else:
        fig, axes = plt.subplots(4, 1, figsize=fig_size, sharex=True, dpi=150)
        axes_flat = list(axes)

    positions = np.arange(1, len(ordered_groups) + 1)
    blocks = compute_family_blocks(ordered_groups, family_map)
    rng = np.random.default_rng(42)

    best_by_fam: Dict[str, Tuple[int, float]] = {}
    for idx_g, g in enumerate(ordered_groups):
        fam = family_map[g]
        vals = df.loc[df['group'] == g, 'PCE'].dropna().values
        score = float(np.mean(vals)) if len(vals) > 0 else -1.0
        if fam not in best_by_fam or score > best_by_fam[fam][1]:
            best_by_fam[fam] = (idx_g, score)
    best_indices = {v[0] for v in best_by_fam.values()}

    for p_idx, mkey in enumerate(metric_keys):
        ax = axes_flat[p_idx]

        # Apply Y scale before frame styling so minor ticks respect log/linear
        yscale = (y_scales or {}).get(mkey, 'linear')
        if yscale == 'log':
            ax.set_yscale('log')
        style_axis_frame(ax, cfg, minor_x=False, minor_y=(yscale == 'linear'))

        for fam, x0, x1 in blocks:
            c = family_colors.get(fam, '#334155')
            if cfg.get('show_bg_shading', True):
                ax.axvspan(x0, x1, color=hex_to_pastel(c, 0.89), alpha=float(cfg.get('bg_alpha', 0.6)), zorder=0)
            if cfg.get('show_dividers', True) and x0 > 0.5:
                ax.axvline(x0, color='#94A3B8', linestyle='-', linewidth=0.85, alpha=0.8, zorder=1)

        data_list = [df.loc[df['group'] == g, mkey].dropna().values for g in ordered_groups]
        if yscale == 'log':
            data_list = [v[v > 0] for v in data_list]

        bp = ax.boxplot(
            data_list,
            positions=positions,
            widths=float(cfg.get('box_width', 0.50)),
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=cfg.get('median_color', '#111827'), linewidth=float(cfg.get('median_lw', 1.8))),
            whiskerprops=dict(color='#475569', linewidth=float(cfg.get('whisker_lw', 1.1))),
            capprops=dict(color='#475569', linewidth=float(cfg.get('whisker_lw', 1.1))),
            boxprops=dict(linewidth=float(cfg.get('box_lw', 1.1))),
            zorder=3,
        )

        all_vals_flat = []
        for i, (patch, g, vals) in enumerate(zip(bp['boxes'], ordered_groups, data_list)):
            fam = family_map[g]
            c = family_colors.get(fam, '#334155')
            patch.set_facecolor(c)
            patch.set_alpha(float(cfg.get('box_alpha', 0.30)))
            patch.set_edgecolor(c)
            if len(vals) > 0:
                all_vals_flat.extend(vals.tolist())
                if cfg.get('show_points', True):
                    jit = float(cfg.get('point_jitter', 0.13))
                    jitter = rng.uniform(-jit, jit, size=len(vals)) if jit > 0 else np.zeros(len(vals))
                    ax.scatter(
                        np.full(len(vals), positions[i]) + jitter,
                        vals,
                        color=c,
                        edgecolors=cfg.get('point_edgecolor', '#FFFFFF'),
                        linewidths=0.65,
                        s=float(cfg.get('point_size', 38)),
                        alpha=float(cfg.get('point_alpha', 0.92)),
                        zorder=5,
                    )
                if cfg.get('show_mean', True):
                    ax.scatter(
                        [positions[i]],
                        [float(np.mean(vals))],
                        marker=cfg.get('mean_marker', 'D'),
                        s=float(cfg.get('mean_size', 30)),
                        facecolor='white',
                        edgecolor='#111827',
                        linewidth=0.95,
                        zorder=6,
                    )

        ymin_u, ymax_u = (None, None)
        if y_limits and mkey in y_limits:
            ymin_u, ymax_u = y_limits[mkey]

        if all_vals_flat:
            dmin, dmax = float(np.min(all_vals_flat)), float(np.max(all_vals_flat))
            if yscale == 'log':
                auto_min = max(1e-3, dmin * 0.5)
                auto_max = dmax * 2.2
            else:
                span = max(dmax - dmin, 1e-3)
                auto_min = min(0.0, dmin) - span * 0.06
                headroom = 0.24 if (cfg.get('show_callouts', True) and callout_mode != 'none') else 0.12
                auto_max = dmax + span * headroom
        else:
            auto_min, auto_max = (0.01, 10.0) if yscale == 'log' else (0.0, 1.0)

        yl0 = ymin_u if ymin_u is not None else auto_min
        yl1 = ymax_u if ymax_u is not None else auto_max
        if yscale == 'log' and yl0 <= 0:
            yl0 = max(1e-3, auto_min)
        if yl1 > yl0:
            ax.set_ylim(yl0, yl1)

        # Optional callout badges
        if cfg.get('show_callouts', True) and callout_mode != 'none':
            should_label_panel = (layout == '2x2') or (mkey == 'PCE')
            if should_label_panel:
                y_pad = (yl1 - yl0) * 0.035 if yscale == 'linear' else 0.0
                for i, (g, vals) in enumerate(zip(ordered_groups, data_list)):
                    if len(vals) == 0:
                        continue
                    if callout_mode == 'best_per_family' and i not in best_indices:
                        continue
                    c = family_colors.get(family_map[g], '#334155')
                    mx, mn = float(np.max(vals)), float(np.mean(vals))
                    txt = f"max {formats[mkey].format(mx)}\n(avg {formats[mkey].format(mn)})"
                    y_pos = (mx * 1.15) if yscale == 'log' else min(mx + y_pad, yl1 - (yl1 - yl0) * 0.13)
                    ax.text(
                        positions[i],
                        y_pos,
                        txt,
                        ha='center',
                        va='bottom',
                        fontsize=float(cfg.get('annot_size', 8.0)),
                        fontweight='bold',
                        color=c,
                        bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=c, lw=0.65, alpha=0.90),
                        zorder=7,
                    )

        if mkey == 'FF' and show_ohmic_25:
            ax.axhline(25.0, color='#DC2626', linestyle=':', linewidth=1.2, zorder=2)
            ax.text(
                1.0 - x_padding + 0.12,
                25.0 + (yl1 - yl0) * 0.02,
                'Ohmic limit (FF = 25%)',
                ha='left', va='bottom',
                fontsize=float(cfg.get('annot_size', 8.0)),
                color='#B91C1C', style='italic', fontweight='bold',
            )

        if cfg.get('show_axis_labels', True):
            ax.set_ylabel(
                y_labels.get(mkey, mkey),
                fontsize=float(cfg.get('axis_label_size', 11.5)),
                fontweight=weight,
                color='#111827',
            )

        ax.set_xlim(1.0 - x_padding, len(ordered_groups) + x_padding)

        if cfg.get('show_panel_letters', True):
            x_pan = -0.055 if layout == '4x1' else -0.12
            ax.text(
                x_pan, 1.04, panel_letters[p_idx], transform=ax.transAxes,
                fontsize=float(cfg.get('title_size', 14.0)), fontweight='bold', color='#0F172A', va='top',
            )

        if layout == '4x1' and p_idx == 0 and len(blocks) > 1 and cfg.get('show_family_headers', True):
            for fam, x0, x1 in blocks:
                xm = 0.5 * (x0 + x1)
                c = family_colors.get(fam, '#334155')
                ax.text(
                    xm, 1.04, fam, transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom',
                    fontsize=float(cfg.get('header_size', 9.2)),
                    fontweight='bold', color=c,
                )

        if layout == '2x2' or p_idx == 3:
            ax.set_xticks(positions)
            xlabels = [group_labels.get(g, g) for g in ordered_groups]
            rot = int(cfg.get('xtick_rotation', 0))
            ha_rot = 'right' if rot > 15 else 'center'
            ax.set_xticklabels(
                xlabels,
                fontsize=float(cfg.get('tick_label_size', 9.5)),
                fontweight=tick_weight,
                color='#1E293B',
                rotation=rot,
                ha=ha_rot,
            )

    # Legend placement (fully customizable ON/OFF, panel, loc, frame, bold, ncol)
    use_legend = cfg.get('show_legend', True) if show_legend is None else show_legend
    if use_legend:
        legend_handles = []
        if cfg.get('show_points', True):
            legend_handles.append(
                plt.Line2D([0], [0], marker='o', color='w', label='Individual pixel',
                           markerfacecolor='#475569', markeredgecolor='white', markersize=7)
            )
        if cfg.get('show_mean', True):
            legend_handles.append(
                plt.Line2D([0], [0], marker=cfg.get('mean_marker', 'D'), color='w', label='Mean',
                           markerfacecolor='white', markeredgecolor='#111827', markersize=6)
            )
        legend_handles.append(
            plt.Line2D([0], [0], color=cfg.get('median_color', '#111827'), lw=float(cfg.get('median_lw', 1.8)), label='Median (IQR)')
        )

        eff_loc = legend_loc if legend_loc is not None else cfg.get('legend_loc', 'upper right')
        user_ncol = int(cfg.get('legend_ncol', 0))
        eff_ncol = user_ncol if user_ncol > 0 else (3 if (layout == '4x1' or eff_loc == 'outside top' or legend_panel == 'top') else 1)

        if legend_panel == 'top':
            fig.legend(
                handles=legend_handles,
                loc='upper center',
                bbox_to_anchor=(0.5, 0.962),
                ncol=eff_ncol,
                frameon=bool(cfg.get('legend_frame', True)),
                facecolor='white',
                edgecolor='#CBD5E1',
                prop={'size': float(cfg.get('legend_size', 8.5)), 'weight': 'bold' if cfg.get('legend_bold', False) else 'normal'},
            )
        else:
            panel_idx_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
            if legend_panel in panel_idx_map:
                leg_ax = axes_flat[panel_idx_map[legend_panel]]
            else:
                leg_ax = axes_flat[1] if layout == '4x1' else axes_flat[0]
            place_legend(
                leg_ax,
                handles=legend_handles,
                loc=eff_loc,
                fontsize=float(cfg.get('legend_size', 8.5)),
                frameon=bool(cfg.get('legend_frame', True)),
                bold=bool(cfg.get('legend_bold', False)),
                ncol=eff_ncol,
            )

    if xlabel and layout == '4x1' and cfg.get('show_axis_labels', True):
        axes_flat[-1].set_xlabel(
            xlabel,
            fontsize=float(cfg.get('axis_label_size', 11.0)),
            fontweight=weight,
            labelpad=10,
            color='#111827',
        )

    if title and cfg.get('show_title', True):
        fig.suptitle(title, fontsize=float(cfg.get('title_size', 14.0)), fontweight=title_weight, y=0.992, color='#0F172A')

    if footnote and cfg.get('show_footnote', True):
        fig.text(0.5, 0.004, footnote, ha='center', fontsize=max(7.2, float(cfg.get('annot_size', 8.0)) - 0.3), color='#475569')

    top_rect = 0.925 if (legend_panel == 'top' and use_legend) else (0.945 if (layout == '4x1' and len(blocks) > 1 and cfg.get('show_family_headers', True)) else 0.96)
    bot_rect = 0.022 if (footnote and cfg.get('show_footnote', True)) else 0.01
    fig.tight_layout(rect=[0.015, bot_rect, 0.995, top_rect])
    return fig


def render_champion_jv_figure(
    records: List[Dict[str, Any]],
    selected_groups: List[str],
    group_labels: Dict[str, str],
    family_map: Dict[str, str],
    family_colors: Dict[str, str],
    cfg: Dict[str, Any],
    fig_size: Tuple[float, float] = (8.8, 5.8),
    title: str = 'Champion J-V Curves',
    xlabel: str = 'Voltage (V)',
    ylabel: str = 'Current Density (mA/cm²)',
    show_forward: bool = True,
    xlim: Tuple[Optional[float], Optional[float]] = (-0.1, 1.18),
    ylim: Tuple[Optional[float], Optional[float]] = (-3.0, 26.5),
    show_legend: Optional[bool] = None,
    legend_loc: Optional[str] = None,
    legend_frame: Optional[bool] = None,
    legend_ncol: int = 1,
    show_scan_note: bool = True,
) -> plt.Figure:
    """Render overlay of Champion J-V curves with full legend, font, and axis range control."""
    apply_rc_style(cfg)
    weight = 'bold' if cfg.get('bold_labels', True) else 'normal'
    title_weight = 'bold' if cfg.get('title_bold', True) else 'normal'

    fig, ax = plt.subplots(figsize=fig_size, dpi=150)
    style_axis_frame(ax, cfg, minor_x=True, minor_y=True)

    fam_count: Dict[str, int] = {}
    ls_cycle = ['-', '-.', ':', (0, (5, 2, 1, 2))]

    for g in selected_groups:
        sub = [r for r in records if r['group'] == g]
        if not sub:
            continue
        best = max(sub, key=lambda r: r['rev']['PCE'] - (100.0 if r['rev']['FF'] > 100.0 else 0.0))
        fam = family_map.get(g, g)
        c = family_colors.get(fam, '#1E293B')
        k = fam_count.get(fam, 0)
        fam_count[fam] = k + 1
        ls = ls_cycle[k % len(ls_cycle)]

        clean_name = group_labels.get(g, g).replace('\n', ' ')
        lbl = f"{clean_name} (Rev {best['rev']['PCE']:.2f}%)"
        if show_forward:
            lbl = f"{clean_name} (Rev {best['rev']['PCE']:.2f}% / Fwd {best['fwd']['PCE']:.2f}%)"

        lw = float(cfg.get('jv_lw', 2.1))
        ax.plot(best['rev_V'], best['rev_J'], linestyle=ls, color=c, lw=lw, label=lbl)
        if show_forward:
            ax.plot(best['fwd_V'], best['fwd_J'], linestyle='--', color=c, lw=max(1.0, lw * 0.62), alpha=float(cfg.get('jv_fwd_alpha', 0.6)))

    ax.axhline(0, color='#334155', lw=0.8)
    ax.axvline(0, color='#334155', lw=0.8)

    if xlim[0] is not None or xlim[1] is not None:
        cur_x0, cur_x1 = ax.get_xlim()
        ax.set_xlim(xlim[0] if xlim[0] is not None else cur_x0, xlim[1] if xlim[1] is not None else cur_x1)
    if ylim[0] is not None or ylim[1] is not None:
        cur_y0, cur_y1 = ax.get_ylim()
        ax.set_ylim(ylim[0] if ylim[0] is not None else cur_y0, ylim[1] if ylim[1] is not None else cur_y1)

    if cfg.get('show_axis_labels', True):
        ax.set_xlabel(xlabel, fontsize=float(cfg.get('axis_label_size', 11.5)), fontweight=weight)
        ax.set_ylabel(ylabel, fontsize=float(cfg.get('axis_label_size', 11.5)), fontweight=weight)
    if title and cfg.get('show_title', True):
        ax.set_title(title, fontsize=float(cfg.get('title_size', 13.5)), fontweight=title_weight, pad=10)

    use_leg = cfg.get('show_legend', True) if show_legend is None else show_legend
    if use_leg:
        place_legend(
            ax,
            loc=legend_loc if legend_loc is not None else cfg.get('legend_loc', 'upper right'),
            fontsize=float(cfg.get('legend_size', 8.5)),
            frameon=cfg.get('legend_frame', True) if legend_frame is None else legend_frame,
            bold=bool(cfg.get('legend_bold', False)),
            ncol=legend_ncol,
        )

    if show_forward and show_scan_note:
        ax.text(
            0.025, 0.04, 'Solid = Reverse scan\nDashed = Forward scan',
            transform=ax.transAxes, fontsize=float(cfg.get('annot_size', 8.0)),
            color='#475569', bbox=dict(boxstyle='round,pad=0.25', fc='#F8FAFC', ec='#CBD5E1'),
        )

    fig.tight_layout()
    return fig


def render_all_jv_grid_figure(
    records: List[Dict[str, Any]],
    ordered_groups: List[str],
    family_map: Dict[str, str],
    family_colors: Dict[str, str],
    cfg: Dict[str, Any],
    ncols: int = 4,
    show_forward: bool = True,
    xlim: Tuple[Optional[float], Optional[float]] = (-0.1, 1.18),
    ylim: Tuple[Optional[float], Optional[float]] = (-4.0, 26.5),
    title: str = 'Individual Pixel J-V Curves by Group',
    show_legend: Optional[bool] = None,
    legend_loc: str = 'upper right',
    panel_size: Tuple[float, float] = (4.2, 3.4),
) -> plt.Figure:
    """Render multi-panel grid of all individual pixel J-V curves with full axis/legend controls."""
    apply_rc_style(cfg)
    title_weight = 'bold' if cfg.get('title_bold', True) else 'normal'
    n = len(ordered_groups)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows), dpi=130)
    axes_flat = np.atleast_1d(axes).flatten()
    pix_palette = ['#1E293B', '#0072B2', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#E69F00', '#64748B', '#0F766E', '#9333EA']

    use_leg = cfg.get('show_legend', True) if show_legend is None else show_legend

    for idx, g in enumerate(ordered_groups):
        ax = axes_flat[idx]
        style_axis_frame(ax, cfg, minor_x=False, minor_y=False)
        sub = sorted([r for r in records if r['group'] == g], key=lambda x: x['mtime'])
        fam = family_map.get(g, g)
        fc = family_colors.get(fam, '#1E293B')
        if cfg.get('show_bg_shading', True):
            ax.set_facecolor(hex_to_pastel(fc, 0.92))

        lw = max(1.0, float(cfg.get('jv_lw', 2.0)) * 0.72)
        for ci, r in enumerate(sub):
            c = pix_palette[ci % len(pix_palette)]
            lbl = f"{r['cell']} ({r['rev']['PCE']:.2f}%)"
            ax.plot(r['rev_V'], r['rev_J'], '-', color=c, lw=lw, alpha=0.92, label=lbl)
            if show_forward:
                ax.plot(r['fwd_V'], r['fwd_J'], '--', color=c, lw=lw * 0.65, alpha=0.55)

        ax.axhline(0, color='#334155', lw=0.7)
        ax.axvline(0, color='#334155', lw=0.7)

        if xlim[0] is not None or xlim[1] is not None:
            cx0, cx1 = ax.get_xlim()
            ax.set_xlim(xlim[0] if xlim[0] is not None else cx0, xlim[1] if xlim[1] is not None else cx1)
        if ylim[0] is not None or ylim[1] is not None:
            cy0, cy1 = ax.get_ylim()
            ax.set_ylim(ylim[0] if ylim[0] is not None else cy0, ylim[1] if ylim[1] is not None else cy1)

        ax.set_title(f'{idx + 1}. {g}', fontsize=float(cfg.get('header_size', 9.5)), fontweight='bold', color=fc)
        if cfg.get('show_axis_labels', True):
            ax.set_xlabel('Voltage (V)', fontsize=max(7.5, float(cfg.get('tick_label_size', 9.0)) - 0.5))
            ax.set_ylabel('J (mA/cm²)', fontsize=max(7.5, float(cfg.get('tick_label_size', 9.0)) - 0.5))
        if use_leg and len(sub) <= 8:
            sub_loc = legend_loc if legend_loc not in ('outside top', 'outside right') else 'upper right'
            place_legend(
                ax,
                loc=sub_loc,
                fontsize=max(6.2, float(cfg.get('legend_size', 8.0)) - 1.2),
                frameon=bool(cfg.get('legend_frame', True)),
                bold=bool(cfg.get('legend_bold', False)),
                ncol=1,
                alpha=0.85,
            )

    for k in range(n, len(axes_flat)):
        axes_flat[k].axis('off')

    if title and cfg.get('show_title', True):
        fig.suptitle(title, fontsize=float(cfg.get('title_size', 14.0)), fontweight=title_weight, y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    return fig


def render_rsh_voc_figure(
    df: pd.DataFrame,
    ordered_groups: List[str],
    family_map: Dict[str, str],
    family_colors: Dict[str, str],
    cfg: Dict[str, Any],
    fig_size: Tuple[float, float] = (8.4, 5.6),
    shunt_threshold: float = 30.0,
    title: str = 'Shunt Resistance (Rsh) vs. Voc Diagnostic',
    xlabel: str = 'Estimated Shunt Resistance near 0 V, Rsh (Ω·cm²)',
    ylabel: str = 'Open-Circuit Voltage, Voc (V)',
    xscale: str = 'log',
    xlim: Tuple[Optional[float], Optional[float]] = (None, None),
    ylim: Tuple[Optional[float], Optional[float]] = (None, None),
    show_legend: Optional[bool] = None,
    legend_loc: Optional[str] = None,
    legend_frame: Optional[bool] = None,
    legend_ncol: int = 1,
    show_cutoff_label: bool = True,
) -> plt.Figure:
    """Render Rsh vs Voc diagnostic scatter with full axis, scale, and legend controls."""
    apply_rc_style(cfg)
    weight = 'bold' if cfg.get('bold_labels', True) else 'normal'
    title_weight = 'bold' if cfg.get('title_bold', True) else 'normal'

    fig, ax = plt.subplots(figsize=fig_size, dpi=150)
    if xscale == 'log':
        ax.set_xscale('log')
    style_axis_frame(ax, cfg, minor_x=(xscale == 'linear'), minor_y=True)

    sub_all = df[df['group'].isin(ordered_groups)].copy()
    seen_fams = []
    for g in ordered_groups:
        f = family_map[g]
        if f not in seen_fams:
            seen_fams.append(f)

    for fam in seen_fams:
        f_groups = [g for g in ordered_groups if family_map[g] == fam]
        sub = sub_all[(sub_all['group'].isin(f_groups)) & (sub_all['Rsh'] > 0.1) & (sub_all['Rsh'] < 1e6)]
        if sub.empty:
            continue
        ax.scatter(
            sub['Rsh'],
            sub['Voc'],
            color=family_colors.get(fam, '#334155'),
            s=float(cfg.get('point_size', 42)) * 1.35,
            alpha=float(cfg.get('point_alpha', 0.9)),
            edgecolors='white',
            linewidth=0.7,
            label=fam,
            zorder=5,
        )

    if xlim[0] is not None or xlim[1] is not None:
        cx0, cx1 = ax.get_xlim()
        x0 = xlim[0] if xlim[0] is not None else cx0
        x1 = xlim[1] if xlim[1] is not None else cx1
        if xscale == 'log' and x0 <= 0:
            x0 = 0.5
        if x1 > x0:
            ax.set_xlim(x0, x1)
    if ylim[0] is not None or ylim[1] is not None:
        cy0, cy1 = ax.get_ylim()
        y0 = ylim[0] if ylim[0] is not None else cy0
        y1 = ylim[1] if ylim[1] is not None else cy1
        if y1 > y0:
            ax.set_ylim(y0, y1)

    if shunt_threshold > 0:
        ax.axvline(shunt_threshold, color='#DC2626', linestyle=':', lw=1.3, zorder=2)
        if show_cutoff_label:
            ax.text(
                shunt_threshold * 0.85, 0.92, f'Shunt cutoff\n({shunt_threshold:.0f} Ω·cm²)',
                transform=ax.get_xaxis_transform(), ha='right', va='top',
                fontsize=float(cfg.get('annot_size', 8.0)), color='#B91C1C', fontweight='bold',
            )

    if cfg.get('show_axis_labels', True):
        ax.set_xlabel(xlabel, fontsize=float(cfg.get('axis_label_size', 11.0)), fontweight=weight)
        ax.set_ylabel(ylabel, fontsize=float(cfg.get('axis_label_size', 11.0)), fontweight=weight)
    if title and cfg.get('show_title', True):
        ax.set_title(title, fontsize=float(cfg.get('title_size', 13.0)), fontweight=title_weight, pad=10)

    if cfg.get('show_grid', True):
        ax.grid(True, which='both', alpha=float(cfg.get('grid_alpha', 0.45)))

    use_leg = cfg.get('show_legend', True) if show_legend is None else show_legend
    if use_leg:
        place_legend(
            ax,
            loc=legend_loc if legend_loc is not None else cfg.get('legend_loc', 'lower right'),
            fontsize=float(cfg.get('legend_size', 8.5)),
            frameon=cfg.get('legend_frame', True) if legend_frame is None else legend_frame,
            bold=bool(cfg.get('legend_bold', False)),
            ncol=legend_ncol,
        )

    fig.tight_layout()
    return fig


def render_chronological_4in1_plotly(
    df_all: pd.DataFrame,
    cfg: Dict[str, Any],
    show_rev: bool = True,
    show_fwd: bool = True,
    rev_color: str = '#FF6B7A',
    fwd_color: str = '#2EC4B6',
    marker_size: int = 8,
    show_group_dividers: bool = True,
    x_range: Tuple[Optional[float], Optional[float]] = (None, None),
    y_limits: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    title: str = 'Chronological 4-in-1 Overview (Earliest → Latest)',
    show_legend: bool = True,
    legend_pos: str = 'top right',
    height: int = 1100,
):
    """Render interactive Plotly 4-in-1 chronological dashboard (X = Processing Order 1..N, Y = PCE, Jsc, Voc, FF)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    df = df_all.sort_values('Processing_Order').copy()

    specs = [
        ('PCE', 'PCE (%)',           'rev_PCE_clean', 'fwd_PCE_clean', '%'),
        ('Jsc', 'Jsc (mA/cm²)',      'rev_Jsc_clean', 'fwd_Jsc_clean', ' mA/cm²'),
        ('Voc', 'Voc (V)',           'rev_Voc_clean', 'fwd_Voc_clean', ' V'),
        ('FF',  'FF (%)',            'rev_FF_clean',  'fwd_FF_clean',  '%'),
    ]

    fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=[s[1] for s in specs],
        vertical_spacing=0.075,
        shared_xaxes=False,
    )

    def make_hover(row, scan_label, col_p, col_v, col_j, col_f):
        sr = row.get('scan_rate', np.nan)
        sr_str = f'{sr:.0f} mV/s' if pd.notna(sr) else 'N/A'
        hi = row.get('HI_pct', np.nan)
        hi_str = f'{hi:+.1f}%' if pd.notna(hi) else 'N/A'
        return (
            f"<b>PO #{int(row['Processing_Order'])} | {row['file']}</b><br>"
            f"Group: {row['group']} | Cell: {row['cell']}<br>"
            f"Time: {row.get('time_str', '')} | Scan: {scan_label} ({sr_str})<br>"
            f"-------------------------<br>"
            f"PCE: {row[col_p]:.2f}%<br>"
            f"Jsc: {row[col_j]:.2f} mA/cm²<br>"
            f"Voc: {row[col_v]:.3f} V<br>"
            f"FF: {row[col_f]:.2f}%<br>"
            f"HI: {hi_str}<extra></extra>"
        )

    x_po = df['Processing_Order'].values
    rev_hovers = [make_hover(r, 'Reverse', 'rev_PCE_clean', 'rev_Voc_clean', 'rev_Jsc_clean', 'rev_FF_clean') for _, r in df.iterrows()]
    fwd_hovers = [make_hover(r, 'Forward', 'fwd_PCE_clean', 'fwd_Voc_clean', 'fwd_Jsc_clean', 'fwd_FF_clean') for _, r in df.iterrows()]

    for row_i, (mkey, ylabel, rcol, fcol, _unit) in enumerate(specs, start=1):
        if show_rev:
            fig.add_trace(
                go.Scatter(
                    x=x_po, y=df[rcol], mode='markers', name='Reverse Scan',
                    legendgroup='Reverse', showlegend=(row_i == 1),
                    marker=dict(size=marker_size, color=rev_color, symbol='circle', line=dict(width=1.0, color='#334155')),
                    customdata=rev_hovers, hovertemplate='%{customdata}',
                ),
                row=row_i, col=1,
            )
        if show_fwd:
            fig.add_trace(
                go.Scatter(
                    x=x_po, y=df[fcol], mode='markers', name='Forward Scan',
                    legendgroup='Forward', showlegend=(row_i == 1),
                    marker=dict(size=marker_size, color=fwd_color, symbol='diamond', line=dict(width=1.0, color='#334155')),
                    customdata=fwd_hovers, hovertemplate='%{customdata}',
                ),
                row=row_i, col=1,
            )

        yl0, yl1 = (y_limits or {}).get(mkey, (None, None))
        y_upd = dict(
            title_text=f'<b>{ylabel}</b>' if cfg.get('bold_labels', True) else ylabel,
            showgrid=bool(cfg.get('show_grid', True)),
            gridcolor='#E2E8F0',
            showline=True, linewidth=float(cfg.get('spine_width', 1.1)), linecolor='#1E293B',
            mirror=bool(cfg.get('boxed_spines', False)),
        )
        if yl0 is not None and yl1 is not None and yl1 > yl0:
            y_upd['range'] = [yl0, yl1]
        fig.update_yaxes(row=row_i, col=1, **y_upd)

    # Group boundary lines along Processing Order
    if show_group_dividers and not df.empty:
        prev_g = None
        g_start = None
        spans = []
        for _, r in df.iterrows():
            po = int(r['Processing_Order'])
            g = r['group']
            if prev_g is None:
                prev_g = g; g_start = po
            elif g != prev_g:
                spans.append((prev_g, g_start, po - 1))
                for ri in range(1, 5):
                    fig.add_vline(x=po - 0.5, line_dash='dot', line_color='#94A3B8', line_width=1.0, row=ri, col=1)
                prev_g = g; g_start = po
        if prev_g is not None:
            spans.append((prev_g, g_start, int(df['Processing_Order'].max())))
        if len(spans) <= 20 and cfg.get('show_family_headers', True):
            for gname, s_po, e_po in spans:
                fig.add_annotation(
                    x=0.5 * (s_po + e_po), y=1.08, xref='x1', yref='y1 domain',
                    text=str(gname)[:16], showarrow=False,
                    font=dict(size=max(8, int(cfg.get('header_size', 9.0))), color='#334155'),
                )

    max_po = int(df['Processing_Order'].max()) if not df.empty else 1
    x0 = x_range[0] if x_range[0] is not None else 0.3
    x1 = x_range[1] if x_range[1] is not None else (max_po + 0.7)
    for ri in range(1, 5):
        fig.update_xaxes(
            title_text='<b>Processing Order (Earliest → Latest)</b>' if (ri == 4 and cfg.get('show_axis_labels', True)) else '',
            range=[x0, x1],
            showgrid=bool(cfg.get('show_grid', True)),
            gridcolor='#F1F5F9',
            showline=True, linewidth=float(cfg.get('spine_width', 1.1)), linecolor='#1E293B',
            mirror=bool(cfg.get('boxed_spines', False)),
            row=ri, col=1,
        )

    leg_map = {
        'top right': dict(orientation='h', yanchor='bottom', y=1.03, xanchor='right', x=1.0),
        'top center': dict(orientation='h', yanchor='bottom', y=1.03, xanchor='center', x=0.5),
        'top left': dict(orientation='h', yanchor='bottom', y=1.03, xanchor='left', x=0.0),
        'outside right': dict(orientation='v', yanchor='top', y=1.0, xanchor='left', x=1.02),
        'bottom center': dict(orientation='h', yanchor='top', y=-0.06, xanchor='center', x=0.5),
    }
    fig.update_layout(
        title=dict(text=f'<b>{title}</b>', x=0.5, font=dict(size=int(cfg.get('title_size', 14)) + 4)) if (title and cfg.get('show_title', True)) else None,
        plot_bgcolor='#FFFFFF',
        paper_bgcolor=cfg.get('fig_bg', '#FFFFFF'),
        font=dict(family=cfg.get('font_family', 'Arial'), size=int(cfg.get('tick_label_size', 10)), color='#111827'),
        showlegend=show_legend,
        legend=leg_map.get(legend_pos, leg_map['top right']),
        height=height,
        hovermode='closest',
        margin=dict(t=85, b=55, l=70, r=40),
    )
    return fig


def render_chronological_4in1_mpl(
    df_all: pd.DataFrame,
    cfg: Dict[str, Any],
    fig_size: Tuple[float, float] = (14.5, 12.5),
    show_rev: bool = True,
    show_fwd: bool = True,
    rev_color: str = '#E11D48',
    fwd_color: str = '#0D9488',
    show_group_dividers: bool = True,
    x_range: Tuple[Optional[float], Optional[float]] = (None, None),
    y_limits: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    title: str = 'Chronological Device Parameters (Earliest → Latest)',
    xlabel: str = 'Processing Order (Earliest → Latest)',
    show_legend: Optional[bool] = None,
    legend_loc: Optional[str] = None,
) -> plt.Figure:
    """Publication-grade Matplotlib version of the 4-in-1 Chronological Processing Order plot."""
    apply_rc_style(cfg)
    weight = 'bold' if cfg.get('bold_labels', True) else 'normal'
    title_weight = 'bold' if cfg.get('title_bold', True) else 'normal'

    df = df_all.sort_values('Processing_Order').copy()
    x_po = df['Processing_Order'].values
    specs = [
        ('PCE', 'PCE (%)',      'rev_PCE_clean', 'fwd_PCE_clean', 'A'),
        ('Jsc', 'Jsc (mA/cm²)', 'rev_Jsc_clean', 'fwd_Jsc_clean', 'B'),
        ('Voc', 'Voc (V)',      'rev_Voc_clean', 'fwd_Voc_clean', 'C'),
        ('FF',  'FF (%)',       'rev_FF_clean',  'fwd_FF_clean',  'D'),
    ]

    fig, axes = plt.subplots(4, 1, figsize=fig_size, sharex=True, dpi=150)

    # Identify group spans along Processing Order
    spans = []
    if not df.empty:
        prev_g, s_po = None, None
        for _, r in df.iterrows():
            po = int(r['Processing_Order']); g = r['group']
            if prev_g is None:
                prev_g, s_po = g, po
            elif g != prev_g:
                spans.append((prev_g, s_po, po - 1))
                prev_g, s_po = g, po
        if prev_g is not None:
            spans.append((prev_g, s_po, int(df['Processing_Order'].max())))

    ms = float(cfg.get('point_size', 38))
    for p_idx, (mkey, ylabel, rcol, fcol, plbl) in enumerate(specs):
        ax = axes[p_idx]
        style_axis_frame(ax, cfg, minor_x=True, minor_y=True)

        if show_group_dividers and len(spans) > 1:
            for si, (gname, s_po, e_po) in enumerate(spans):
                if si > 0:
                    ax.axvline(s_po - 0.5, color='#94A3B8', linestyle=':', linewidth=0.9, alpha=0.85, zorder=1)
                if p_idx == 0 and cfg.get('show_family_headers', True) and len(spans) <= 22:
                    ax.text(
                        0.5 * (s_po + e_po), 1.03, str(gname)[:14],
                        transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                        fontsize=max(6.8, float(cfg.get('header_size', 8.5)) - 0.8),
                        rotation=20 if len(spans) > 10 else 0,
                        fontweight='bold', color='#334155',
                    )

        if show_rev:
            ax.scatter(x_po, df[rcol], color=rev_color, marker='o', s=ms, edgecolors='white', linewidths=0.6, alpha=0.9, label='Reverse Scan', zorder=4)
        if show_fwd:
            ax.scatter(x_po, df[fcol], color=fwd_color, marker='D', s=ms * 0.85, edgecolors='white', linewidths=0.6, alpha=0.85, label='Forward Scan', zorder=4)

        yl0, yl1 = (y_limits or {}).get(mkey, (None, None))
        if yl0 is not None or yl1 is not None:
            cy0, cy1 = ax.get_ylim()
            ax.set_ylim(yl0 if yl0 is not None else cy0, yl1 if yl1 is not None else cy1)

        if cfg.get('show_axis_labels', True):
            ax.set_ylabel(ylabel, fontsize=float(cfg.get('axis_label_size', 11.5)), fontweight=weight)
        if cfg.get('show_panel_letters', True):
            ax.text(-0.055, 1.04, plbl, transform=ax.transAxes, fontsize=float(cfg.get('title_size', 14.0)), fontweight='bold', va='top')

    max_po = int(df['Processing_Order'].max()) if not df.empty else 1
    x0 = x_range[0] if x_range[0] is not None else 0.3
    x1 = x_range[1] if x_range[1] is not None else (max_po + 0.7)
    axes[-1].set_xlim(x0, x1)
    if xlabel and cfg.get('show_axis_labels', True):
        axes[-1].set_xlabel(xlabel, fontsize=float(cfg.get('axis_label_size', 11.5)), fontweight=weight, labelpad=8)

    use_leg = cfg.get('show_legend', True) if show_legend is None else show_legend
    if use_leg and (show_rev or show_fwd):
        place_legend(
            axes[0],
            loc=legend_loc if legend_loc is not None else cfg.get('legend_loc', 'upper right'),
            fontsize=float(cfg.get('legend_size', 8.5)),
            frameon=bool(cfg.get('legend_frame', True)),
            bold=bool(cfg.get('legend_bold', False)),
            ncol=2 if (legend_loc == 'outside top') else 1,
        )

    if title and cfg.get('show_title', True):
        fig.suptitle(title, fontsize=float(cfg.get('title_size', 14.0)), fontweight=title_weight, y=0.992)

    fig.tight_layout(rect=[0.015, 0.01, 0.995, 0.94])
    return fig


def render_po_jv_overlay(
    records: List[Dict[str, Any]],
    po_numbers: List[int],
    cfg: Dict[str, Any],
    fig_size: Tuple[float, float] = (9.2, 5.8),
    title: str = 'J-V Curves by Processing Order',
    xlabel: str = 'Voltage (V)',
    ylabel: str = 'Current Density (mA/cm²)',
    show_forward: bool = True,
    show_mpp: bool = True,
    xlim: Tuple[Optional[float], Optional[float]] = (-0.1, 1.3),
    ylim: Tuple[Optional[float], Optional[float]] = (-2.0, 28.0),
    show_legend: Optional[bool] = None,
    legend_loc: Optional[str] = None,
    legend_frame: Optional[bool] = None,
) -> plt.Figure:
    """Overlay individual J-V curves by Processing Order numbers (with gold MPP star markers like Script 2)."""
    apply_rc_style(cfg)
    weight = 'bold' if cfg.get('bold_labels', True) else 'normal'
    title_weight = 'bold' if cfg.get('title_bold', True) else 'normal'

    fig, ax = plt.subplots(figsize=fig_size, dpi=150)
    style_axis_frame(ax, cfg, minor_x=True, minor_y=True)

    rec_by_po = {int(r['processing_order']): r for r in records}
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(po_numbers), 1)))
    lw = float(cfg.get('jv_lw', 2.0))

    for ci, po in enumerate(po_numbers):
        r = rec_by_po.get(po)
        if r is None:
            continue
        c = colors[ci % len(colors)]
        sr = r.get('scan_rate', np.nan)
        sr_s = f' | {sr:.0f} mV/s' if pd.notna(sr) else ''
        lbl = f"PO {po} | {r['group']} {r['cell']} (R {r['rev']['PCE']:.2f}%){sr_s}"
        ax.plot(r['rev_V'], r['rev_J'], '-', color=c, lw=lw, label=lbl)
        if show_forward:
            ax.plot(r['fwd_V'], r['fwd_J'], '--', color=c, lw=max(1.0, lw * 0.6), alpha=float(cfg.get('jv_fwd_alpha', 0.6)))
        if show_mpp:
            rv, rj = r['rev_V'], r['rev_J']
            mask = (rv > 0) & (rj > 0)
            if np.any(mask):
                p = rv[mask] * rj[mask]
                k = int(np.argmax(p))
                ax.scatter([rv[mask][k]], [rj[mask][k]], marker='*', s=130, color='gold', edgecolor='black', linewidth=0.7, zorder=10)

    ax.axhline(0, color='#334155', lw=0.8)
    ax.axvline(0, color='#334155', lw=0.8)
    if xlim[0] is not None or xlim[1] is not None:
        cx0, cx1 = ax.get_xlim()
        ax.set_xlim(xlim[0] if xlim[0] is not None else cx0, xlim[1] if xlim[1] is not None else cx1)
    if ylim[0] is not None or ylim[1] is not None:
        cy0, cy1 = ax.get_ylim()
        ax.set_ylim(ylim[0] if ylim[0] is not None else cy0, ylim[1] if ylim[1] is not None else cy1)

    if cfg.get('show_axis_labels', True):
        ax.set_xlabel(xlabel, fontsize=float(cfg.get('axis_label_size', 11.5)), fontweight=weight)
        ax.set_ylabel(ylabel, fontsize=float(cfg.get('axis_label_size', 11.5)), fontweight=weight)
    if title and cfg.get('show_title', True):
        ax.set_title(title, fontsize=float(cfg.get('title_size', 13.5)), fontweight=title_weight, pad=10)

    use_leg = cfg.get('show_legend', True) if show_legend is None else show_legend
    if use_leg:
        place_legend(
            ax,
            loc=legend_loc if legend_loc is not None else 'outside right',
            fontsize=float(cfg.get('legend_size', 8.2)),
            frameon=cfg.get('legend_frame', True) if legend_frame is None else legend_frame,
            bold=bool(cfg.get('legend_bold', False)),
            ncol=1,
        )

    fig.tight_layout()
    return fig

