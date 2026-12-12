"""Publication figures.

Each function takes the arrays an experiment or study returned and draws one
of the paper's figures; nothing here touches the model or the assimilation,
so figures can be redrawn from the cached results without re-running anything.

The pandas/seaborn panels are imported lazily inside the two figures that use
them, so the rest of the package only needs numpy and matplotlib.

Figure files are only written when the caller passes ``save_path``; otherwise
the figure is merely returned (and shown by ``plt.show`` in the scripts).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from . import ovr
from .config import NO_DA_TIME_REFERENCE, SPINUP_DISCARD_STEPS


def save_figure(fig, save_path: str | Path | None) -> None:
    """Write the figure to ``save_path`` if one was given."""
    if save_path is None:
        return
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300)
    print(f"[figure] saved {save_path}")


def _network_comparison_axes(
    ax,
    time: np.ndarray,
    values: np.ndarray,
    *,
    n_random: int,
    n_equidistant: int,
    highlighted_label: str,
    value_label: str,
    highlight_marker=None,
    highlight_lw: float = 2.5,
    legend_fontsize: int = 17,
    legend_ncol: int = 2,
) -> None:
    """Draw the recurring random-envelope / equidistant-lines / highlighted curve panel.

    The envelope spans the ``n_random`` random networks, the dashed grey lines
    are the ``n_equidistant`` equidistant networks and the highlighted curve is
    the targeted (or most-frequent) network - the last column of ``values``.
    """
    targeted = n_random + n_equidistant
    ax.fill_between(
        time,
        values[:, :n_random].min(axis=1),
        values[:, :n_random].max(axis=1),
        color='skyblue',
        alpha=0.45,
        label='Random sites',
    )
    for i in range(n_random, targeted):
        ax.plot(time, values[:, i], color='gray', lw=2, dashes=(3, 2), alpha=0.7)
    ax.plot(
        time,
        values[:, targeted],
        color='darkred',
        lw=highlight_lw,
        marker=highlight_marker,
        label=highlighted_label,
    )
    ax.set_ylabel(value_label, fontsize=17)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color='gray', lw=1.5))
    labels.append('Equidistant sites')
    ax.legend(handles, labels, fontsize=legend_fontsize, ncol=legend_ncol)
    ax.grid(axis='y', linestyle='--')


# ---------------------------------------------------------------------------
# figure 1: fixed against targeted observation sites
# ---------------------------------------------------------------------------
def figure1_observation_sites(
    prior_spread: np.ndarray,
    posterior_spread: np.ndarray,
    prior_rmse: np.ndarray,
    posterior_rmse: np.ndarray,
    *,
    delta_t: float,
    n_random: int = 45,
    n_equidistant: int = 4,
):
    """Posterior spread and RMSE of random, equidistant and targeted sites."""
    time = delta_t * np.arange(prior_spread.size)
    fig = plt.figure(figsize=(10, 6))

    ax1 = fig.add_subplot(2, 1, 1)
    ax1.plot(time, prior_spread, color='k', marker='o', lw=3, label='prior spread')
    _network_comparison_axes(
        ax1,
        time,
        posterior_spread,
        n_random=n_random,
        n_equidistant=n_equidistant,
        highlighted_label='OVR-maximized sites',
        value_label='Spread',
        highlight_marker='o',
    )
    ax1.set_xticks(delta_t * np.arange(0, 51, 10))
    ax1.set_xticklabels([])
    ax1.set_xlim(-0.05, 2.55)
    ax1.set_yticks(np.arange(1, 4))
    ax1.tick_params(axis='y', labelsize=17)
    ax1.set_ylim(0.5, 4.2)
    ax1.set_title(
        'Impact of Observation Location Selection on Data Assimilation', fontsize=19
    )

    ax2 = fig.add_subplot(2, 1, 2)
    ax2.plot(time, prior_rmse, color='k', marker='o', lw=3, label='prior RMSE')
    _network_comparison_axes(
        ax2,
        time,
        posterior_rmse,
        n_random=n_random,
        n_equidistant=n_equidistant,
        highlighted_label='OVR-maximized sites',
        value_label='RMSE',
        highlight_marker='o',
    )
    ax2.set_xticks(delta_t * np.arange(0, 51, 10))
    ax2.tick_params(axis='x', labelsize=17)
    ax2.set_xlim(-0.05, 2.55)
    ax2.set_xlabel('Time (TUs)', fontsize=17)
    ax2.set_yticks(np.arange(1, 6, 2))
    ax2.tick_params(axis='y', labelsize=17)
    ax2.set_ylim(0.5, 5.5)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# figure 2: targeted sites assimilated in selection order or sorted order
# ---------------------------------------------------------------------------
def figure2_observation_order(
    rmse: np.ndarray,
    spread: np.ndarray,
    rmse_sorted_order: np.ndarray,
    spread_sorted_order: np.ndarray,
    *,
    delta_t: float,
    window: tuple[int, int] = (200, 1000),
):
    """Same targeted sites, assimilated in selection order (top) and sorted order (bottom)."""
    start, stop = window
    time = delta_t * np.arange(start, stop)
    panels = [
        (rmse[start:stop], spread[start:stop]),
        (rmse_sorted_order[start:stop], spread_sorted_order[start:stop]),
    ]

    fig = plt.figure(figsize=(10, 6))
    grid = fig.add_gridspec(
        2,
        1,
        height_ratios=[1, 1],
        hspace=0.25,
        top=0.92,
        bottom=0.12,
        left=0.12,
        right=0.96,
    )

    axes = [fig.add_subplot(grid[0])]
    axes.append(fig.add_subplot(grid[1], sharex=axes[0]))
    for index, (ax, (rmse_series, spread_series)) in enumerate(zip(axes, panels)):
        ax.plot(time, rmse_series, c='darkred', lw=1, label='RMSE')
        ax.plot(time, spread_series, c='darkblue', lw=1, label='Spread')
        ax.set_ylim(0.5, 4)
        ax.set_xlim(delta_t * start, delta_t * stop)
        ax.grid(axis='y', ls='--', alpha=0.6)
        ax.legend(loc='upper left', fontsize=15, ncol=2, frameon=False)
        ax.tick_params(axis='y', labelsize=15)
        ax.text(
            0.7,
            0.95,
            f'Mean RMSE: {np.mean(rmse_series):.2f}\nMean spread: {np.mean(spread_series):.2f}',
            transform=ax.transAxes,
            va='top',
            ha='left',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='w', alpha=0.8),
            fontsize=15,
            color='k',
        )
        if index == 0:
            ax.tick_params(axis='x', labelbottom=False)
            ax.set_title(
                'Impact of Optimal Observation Order in Data Assimilation', fontsize=19
            )
        else:
            ax.tick_params(axis='both', labelsize=15)
            ax.set_xlabel('Time (TUs)', fontsize=15)
    return fig


# ---------------------------------------------------------------------------
# figure 3: which sites the targeted run selected, and how often
# ---------------------------------------------------------------------------
def figure3_adaptive_diagnostics(
    prior_spread: np.ndarray,
    sites_sorted: np.ndarray,
    metric_values: np.ndarray,
    *,
    model_dim: int,
    delta_t: float,
    every_n_steps: int,
    n_steps: int,
):
    """Prior spread with the selected sites marked, OVR distributions and site frequency."""
    try:
        import pandas as pd
        import seaborn as sns
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "figure 3 needs pandas and seaborn for its violin panel; "
            "install them with 'pip install pandas seaborn'"
        ) from exc

    selected_flags, counts = ovr.selection_counts(sites_sorted, model_dim)

    fig = plt.figure(figsize=(10, 6))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.2], wspace=0.25, hspace=0.35)

    # left: prior spread, one row per observation time, selected sites overlaid
    ax1 = fig.add_subplot(grid[:, 0])
    mesh = ax1.pcolormesh(
        np.arange(model_dim),
        np.arange(0, n_steps, every_n_steps),
        prior_spread[0:n_steps:every_n_steps],
        cmap='OrRd',
        vmin=0,
        vmax=5,
    )
    colorbar = fig.colorbar(mesh, ax=ax1, shrink=0.5)
    colorbar.ax.tick_params(labelsize=10)

    step_index, variable_index = np.where(selected_flags)
    ax1.scatter(
        variable_index,
        every_n_steps * step_index,
        s=15,
        c='k',
        marker='o',
        alpha=0.5,
        edgecolor='none',
        linewidths=0,
        label='Selected',
    )
    ax1.set_title('X prior spread', fontsize=17)
    ax1.set_xlabel('Variable Index', fontsize=17)
    ax1.set(xticks=np.arange(0, model_dim, 10), yticks=np.arange(700, 1001, 100))
    ax1.set_yticklabels(delta_t * np.arange(700, 1001, 100))
    ax1.set_ylabel('Time(TUs)', fontsize=17)
    ax1.tick_params(axis='both', labelsize=15)
    ax1.set_ylim(700, 1000)

    # top right: OVR of the 1st, 4th, 7th and 10th selected site
    ax2 = fig.add_subplot(grid[0, 1])
    columns = [0, 3, 6, 9]
    metric_frame = pd.DataFrame(
        metric_values[:, columns], columns=['1st', '4th', '7th', '10th']
    )
    sns.violinplot(data=metric_frame, inner='quartile', palette='Set2', ax=ax2)
    ax2.set_yticks(np.arange(10, 40, 10))
    ax2.grid(axis='y', ls='--', alpha=0.4)
    ax2.tick_params(axis='both', labelsize=15)
    ax2.set_title('Distribution of OVR', fontsize=17)
    for i, median in enumerate(metric_frame.median()):
        ax2.text(
            i,
            median,
            f'{median:.2f}',
            ha='center',
            va='center',
            color='yellow',
            fontsize=12,
            fontweight='bold',
        )

    # bottom right: how often each grid was selected
    ax3 = fig.add_subplot(grid[1, 1])
    ax3.stem(
        np.arange(0, model_dim),
        counts,
        linefmt='gray',
        markerfmt='ro',
        basefmt=" ",
        label='Observation Count',
    )
    ax3.set_title('Observation Count', fontsize=17)
    ax3.set_xlabel('Variable Index', fontsize=17)
    ax3.set_xticks(np.arange(0, model_dim + 1, 10))
    ax3.tick_params(axis='both', labelsize=15)
    ax3.set_xlim(-0.5, model_dim - 0.5)
    ax3.set_yticks([45, 68])
    ax3.set_ylim(0, 100)
    ax3.grid(axis='y', ls='--', alpha=0.4)
    return fig


# ---------------------------------------------------------------------------
# figure 4: fixed observational networks
# ---------------------------------------------------------------------------
def figure4_fixed_networks(
    rmse: np.ndarray,
    rmss: np.ndarray,
    *,
    delta_t: float,
    n_random: int = 45,
    n_equidistant: int = 4,
    n_steps: int = 1000,
    time_window: tuple[float, float] = (10, 50.2),
):
    """RMSE and spread time series of fixed networks, with their means beside them."""
    time = delta_t * np.arange(n_steps)
    discard = SPINUP_DISCARD_STEPS

    fig = plt.figure(figsize=(12, 8))
    grid = gridspec.GridSpec(2, 2, width_ratios=[5, 1], wspace=0.1)
    fig.suptitle(
        'Data Assimilation Results with Fixed Observational Network', fontsize=19
    )

    # top: spread
    ax1 = fig.add_subplot(grid[0, 0])
    _network_comparison_axes(
        ax1,
        time,
        rmss,
        n_random=n_random,
        n_equidistant=n_equidistant,
        highlighted_label='Most-frequent sites',
        value_label='Spread',
        highlight_lw=1.5,
        legend_fontsize=14,
        legend_ncol=3,
    )
    ax1.set_yticks(np.arange(1, 5))
    ax1.tick_params(axis='y', labelsize=17)
    ax1.set_ylim(0.5, 4.8)
    ax1.set_xlim(*time_window)
    ax1.set_xticklabels([])

    # narrow panel: mean spread of every network
    ax2 = fig.add_subplot(grid[0, 1])
    ax2.scatter(
        np.ones(n_random),
        rmss[discard:, :n_random].mean(axis=0),
        s=10,
        color='skyblue',
        linestyle='None',
        label='Random sites',
    )
    ax2.scatter(
        0.95 * np.ones(n_equidistant),
        rmss[discard:, n_random : n_random + n_equidistant].mean(axis=0),
        s=10,
        color='gray',
        linestyle='None',
        label='Equidistant sites',
    )
    ax2.scatter(
        1.01,
        rmss[discard:, -1].mean(),
        s=50,
        color='darkred',
        marker='o',
        linestyle='None',
        label='Most-frequent sites',
    )
    ax2.yaxis.set_label_position("right")
    ax2.yaxis.tick_right()
    ax2.set_yticks(np.arange(2.2, 3, 0.2))
    ax2.tick_params(axis='y', labelsize=15)
    ax2.set_ylabel('Mean Spread', fontsize=17)
    ax2.set_xticks([])
    ax2.set_xlim(0.5, 1.5)

    # bottom: RMSE
    ax3 = fig.add_subplot(grid[1, 0])
    _network_comparison_axes(
        ax3,
        time,
        rmse,
        n_random=n_random,
        n_equidistant=n_equidistant,
        highlighted_label='Most-frequent sites',
        value_label='RMSE',
        highlight_lw=1.5,
        legend_fontsize=14,
        legend_ncol=3,
    )
    ax3.set_yticks(np.arange(1, 5))
    ax3.tick_params(axis='y', labelsize=17)
    ax3.set_ylim(0.5, 4.8)
    ax3.set_xlim(*time_window)
    ax3.tick_params(axis='x', labelsize=17)
    ax3.set_xticks(np.arange(10, 52, 10))
    ax3.set_xlabel('Time(TUs)', fontsize=17)

    # narrow panel: mean RMSE of every network
    ax4 = fig.add_subplot(grid[1, 1])
    ax4.scatter(
        np.ones(n_random),
        rmse[discard:, :n_random].mean(axis=0),
        s=10,
        color='skyblue',
        linestyle='None',
        label='Random sites',
    )
    ax4.scatter(
        0.95 * np.ones(n_equidistant),
        rmse[discard:, n_random : n_random + n_equidistant].mean(axis=0),
        s=10,
        color='gray',
        linestyle='None',
        label='Equidistant sites',
    )
    ax4.scatter(
        1.01,
        rmse[discard:, -1].mean(),
        s=50,
        color='darkred',
        marker='o',
        linestyle='None',
        label='Most-frequent sites',
    )
    ax4.yaxis.set_label_position("right")
    ax4.yaxis.tick_right()
    ax4.set_yticks(np.arange(2.2, 2.9, 0.2))
    ax4.tick_params(axis='y', labelsize=15)
    ax4.set_xticks([])
    ax4.set_ylabel('Mean RMSE', fontsize=17)
    ax4.set_xlim(0.5, 1.5)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# figure 5: targeted observation without localization
# ---------------------------------------------------------------------------
def figure5_localization_necessity(
    rmse: np.ndarray,
    spread: np.ndarray,
    metric_values: np.ndarray,
    sites_sorted: np.ndarray,
    *,
    delta_t: float,
    model_dim: int,
    window: tuple[int, int] = (200, 1000),
):
    """Diagnostics of the run that rank sites with an unlocalized metric.

    The bottom-right panel counts how often each grid was selected; the
    original script filled that panel with ``np.random.randint`` placeholder
    values, which is replaced here by the actual counts the panel is titled for.
    """
    try:
        import pandas as pd
        import seaborn as sns
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "figure 5 needs pandas and seaborn for its violin panel; "
            "install them with 'pip install pandas seaborn'"
        ) from exc

    start, stop = window
    time = delta_t * np.arange(start, stop)
    _, counts = ovr.selection_counts(sites_sorted, model_dim)

    fig = plt.figure(figsize=(10, 7))
    grid = gridspec.GridSpec(
        2,
        2,
        width_ratios=[1, 1],
        hspace=0.5,
        top=0.92,
        bottom=0.12,
        left=0.12,
        right=0.96,
    )
    fig.suptitle('Ignoring Localization in Targeted Observation', fontsize=19)

    # top: RMSE and spread of the unlocalized targeted run
    ax1 = fig.add_subplot(grid[0, 0:2])
    ax1.plot(time, rmse[start:stop], c='darkred', lw=1, label='RMSE')
    ax1.plot(time, spread[start:stop], c='darkblue', lw=1, label='Spread')
    ax1.set_ylim(0.5, 4)
    ax1.set_xlim(delta_t * start, delta_t * stop)
    ax1.grid(axis='y', ls='--', alpha=0.6)
    ax1.legend(loc='upper left', fontsize=15, ncol=2, frameon=False)
    ax1.tick_params(axis='both', labelsize=15)
    ax1.set_xlabel('Time(TUs)', fontsize=17)
    ax1.text(
        0.7,
        0.95,
        f'Mean RMSE: {np.mean(rmse[start:stop]):.2f}\n'
        f'Mean spread: {np.mean(spread[start:stop]):.2f}',
        transform=ax1.transAxes,
        va='top',
        ha='left',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='w', alpha=0.8),
        fontsize=15,
        color='k',
    )

    # bottom left: OVRg of the 1st, 4th, 7th and 10th selected site
    ax2 = fig.add_subplot(grid[1, 0])
    metric_frame = pd.DataFrame(
        metric_values[:, [0, 3, 6, 9]], columns=['1st', '4th', '7th', '10th']
    )
    sns.violinplot(data=metric_frame, inner='quartile', palette='Set2', ax=ax2)
    ax2.set_yticks(np.arange(10, 40, 10))
    ax2.set_ylim(0, 110)
    ax2.grid(axis='y', ls='--', alpha=0.4)
    ax2.tick_params(axis='both', labelsize=15)
    ax2.set_title('Distribution of OVRg', fontsize=17)
    for i, median in enumerate(metric_frame.median()):
        ax2.text(
            i,
            median,
            f'{median:.2f}',
            ha='center',
            va='center',
            color='yellow',
            fontsize=12,
            fontweight='bold',
        )

    # bottom right: how often each grid was selected
    ax3 = fig.add_subplot(grid[1, 1])
    ax3.stem(
        np.arange(0, model_dim),
        counts,
        linefmt='gray',
        markerfmt='ro',
        basefmt=" ",
        label='Observation Count',
    )
    ax3.set_title('Observation Count', fontsize=17)
    ax3.set_xlabel('Variable Index', fontsize=17)
    ax3.set_ylim(-1, 100)
    ax3.set_xticks(np.arange(0, model_dim + 1, 10))
    ax3.tick_params(axis='both', labelsize=15)
    ax3.grid(axis='y', ls='--', alpha=0.4)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# figure 6: sites selected from one prior under different localizations
# ---------------------------------------------------------------------------
def _localization_panel(
    ax,
    x_data: np.ndarray,
    prior_var: np.ndarray,
    sites: np.ndarray,
    metric_values: np.ndarray,
    *,
    panel_index: int,
    localizations: np.ndarray,
    model_dim: int,
) -> None:
    """One stacked panel: prior variance plus the OVR bars of each localization."""
    xlim = (-0.5, model_dim - 0.5)
    ylim1 = (0, 15)
    ylim2 = (0, 15)
    yticks1 = np.arange(0, 16, 5)
    yticks2 = np.arange(0, 16, 5)
    xlabel = 'Observed Variables'
    ylabel = 'Prior Variance'
    ylabel_twin = 'OVR'
    fontsize_label = 15
    fontsize_tick = 13
    colors = ['k', 'r', 'b']
    bar_width = 0.25

    xticks = np.unique(sites)
    ax.plot(x_data, prior_var, c='k', lw=0.5, zorder=5)
    ax.fill_between(
        x_data, prior_var, facecolor='lightgray', lw=0.35, edgecolor='white', zorder=1
    )
    ax.set(xlim=xlim, ylim=ylim1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks1)
    ax.tick_params(axis='both', labelsize=fontsize_tick)
    if panel_index == 2:
        ax.set_ylabel(ylabel, fontsize=fontsize_label)
    if panel_index == 4:
        ax.set_xlabel(xlabel, fontsize=fontsize_label)

    twin = ax.twinx()
    for j, half_width in enumerate(localizations):
        twin.bar(
            sites[j, :] + j * bar_width - 0.18,
            metric_values[j, :],
            color=colors[j],
            alpha=0.8,
            width=bar_width,
            label=f'c={half_width:g}',
        )
    twin.spines['top'].set_visible(False)
    twin.spines['left'].set_visible(True)
    twin.spines['right'].set_visible(True)
    twin.spines['right'].set_color('darkblue')
    twin.yaxis.label.set_color('darkblue')
    twin.tick_params(axis='y', colors='darkblue')
    twin.set_ylabel(ylabel_twin, fontsize=fontsize_label)
    if panel_index == 2:
        twin.set(ylim=(0, 30))
        twin.set_yticks(np.arange(0, 26, 10))
        twin.legend(loc='upper center', ncol=3, fontsize=fontsize_tick)
    elif panel_index == 1 or panel_index == 4:
        twin.set(ylim=(0, 25))
        twin.set_yticks(np.arange(0, 26, 10))
    else:
        twin.set(ylim=ylim2)
        twin.set_yticks(yticks2)
    twin.tick_params(axis='both', labelsize=fontsize_tick)


def figure6_localization_sites(
    prior_spread: np.ndarray,
    metric_values_set: np.ndarray,
    sites_set: np.ndarray,
    *,
    model_dim: int,
    localizations: np.ndarray,
    first_cycle: int = 5,
):
    """Which sites each localization matrix selects from one common prior.

    Five stacked panels, one analysis cycle each: the grey area is that cycle's
    prior variance and the black/red/blue bars are the OVR of the sites
    selected under ``c = 4``, ``c = 8`` and ``c = 16``.
    """
    x_data = np.arange(model_dim)
    prior_var = prior_spread**2
    n_panels = 5

    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 8))
    fig.subplots_adjust(hspace=0.5)
    for i, ax in enumerate(axes.flatten()):
        cycle = first_cycle + i
        _localization_panel(
            ax,
            x_data,
            prior_var[cycle],
            sites_set[:, cycle],
            metric_values_set[:, cycle],
            panel_index=i,
            localizations=localizations,
            model_dim=model_dim,
        )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# figure 7: cost of fixed against targeted assimilation
# ---------------------------------------------------------------------------
def figure7_da_timing(
    panels,
    *,
    no_da_time: float = NO_DA_TIME_REFERENCE,
    ratio_fixups: dict | None = None,
    ratio_mean_from: int = 8,
):
    """Assimilation cost against the number of observations, one panel per localization.

    Parameters
    ----------
    panels
        Sequence of ``(localization, n_obs, times_fixed, times_targeted)``
        tuples, one per subplot.
    no_da_time
        Cost of the no-assimilation control run, the denominator of the ratio.
    ratio_fixups
        Optional ``{localization: (index, value)}`` corrections applied to the
        ratio series.  The original script hard-coded ``ratio[0] = 1.56`` for
        ``c = 8``; that entry is reproduced through this argument.
    ratio_mean_from
        Index the printed mean ratio starts at, so that the first few
        observation counts - where the ratio is dominated by noise - are
        excluded, as in the original.
    """
    fig = plt.figure(figsize=(15, 5))
    n_panels = len(panels)

    for i, (localization, n_obs, times_fixed, times_targeted) in enumerate(panels):
        n_obs = np.asarray(n_obs)
        times_fixed = np.asarray(times_fixed)
        times_targeted = np.asarray(times_targeted)
        ratio = (times_targeted - times_fixed) / (times_fixed - no_da_time)
        if ratio_fixups and localization in ratio_fixups:
            index, value = ratio_fixups[localization]
            ratio[index] = value

        ax = fig.add_subplot(1, n_panels, i + 1)
        ax.plot(
            n_obs,
            times_fixed,
            label='Fixed DA Time',
            color='darkblue',
            linestyle='-',
            marker='o',
        )
        ax.plot(
            n_obs,
            times_targeted,
            label='Adaptive DA Time',
            color='darkred',
            linestyle='--',
            marker='x',
        )
        ax.plot(0, no_da_time, 'ko', label='No DA Time')
        ax.set_title(f'Comparison of DA Times \n ($c$={localization:g})', fontsize=17)
        ax.set_xlabel('Number of Observations', fontsize=17)
        ax.set_xticks(np.arange(0, 21, 4))
        ax.tick_params(axis='x', labelsize=17)
        if i == 0:
            ax.set_ylabel('Data Assimilation Time (seconds)', fontsize=17)
        ax.set_yticks(np.arange(2, 10, 2))
        ax.tick_params(axis='y', labelsize=17)
        ax.grid(axis='y', linestyle='--')
        ax.legend(loc='upper left', fontsize=17)

        twin = ax.twinx()
        twin.set_ylim(0, 4)
        twin.set_yticks(np.arange(0, 2.1, 0.5))
        if i == n_panels - 1:
            twin.set_ylabel('Time Increase Ratio', fontsize=17)
            twin.tick_params(axis='y', labelsize=17)
        else:
            twin.set_yticklabels([])
        twin.bar(n_obs, ratio, color='#a9a9a9', alpha=0.6, label='Ratio')
        twin.text(
            15,
            1,
            f'Mean Ratio = {np.mean(ratio[ratio_mean_from:]):.3f}',
            fontsize=15,
            ha='center',
            va='center',
        )

    fig.tight_layout()
    return fig
