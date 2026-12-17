import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from latent_calendar.generate import wide_format_dataframe
from latent_calendar.model.latent_calendar import DummyModel, LatentCalendar
from latent_calendar.plot.core.calendar import plot_calendar
from latent_calendar.plot.core.model import plot_model_components
from latent_calendar.plot.iterate import iterate_matrix
from latent_calendar.segments import create_box_segment, stack_segments


@pytest.fixture
def calendar_data():
    return np.ones((7, 168))


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
    ],
)
def test_plot_calendar(calendar_data: pd.DataFrame, kwargs) -> None:
    """Test the plot_calendar function."""
    ax = plot_calendar(
        iterate_matrix(calendar_data),
        **kwargs,
    )

    assert isinstance(ax, plt.Axes)


@pytest.fixture
def mock_data() -> pd.DataFrame:
    return wide_format_dataframe(10, rate=1.0, random_state=42)


@pytest.fixture
def mock_latent_calendar(mock_data) -> LatentCalendar:
    model = LatentCalendar()
    model.fit(mock_data.to_numpy())

    return model


def test_plot_model_components(mock_latent_calendar) -> None:
    """Test the plot_model_components function."""
    plot_model_components(mock_latent_calendar)


def test_plot_model_components_subset(mock_latent_calendar) -> None:
    with pytest.raises(ValueError):
        plot_model_components(
            mock_latent_calendar, components=[mock_latent_calendar.n_components]
        )


@pytest.fixture
def df_segments() -> pd.DataFrame:
    mornings = create_box_segment(
        day_start=0, day_end=5, hour_start=7, hour_end=10, name="Mornings"
    )
    evenings = create_box_segment(
        day_start=0, day_end=5, hour_start=18, hour_end=22, name="Evenings"
    )
    return stack_segments([mornings, evenings])


def get_plot_titles(model, **kwargs) -> list[str]:
    plt.close("all")
    plot_model_components(model, **kwargs)
    titles = [ax.get_title() for ax in plt.gcf().axes]
    plt.close("all")

    return titles


def test_plot_model_components_fallback_titles(mock_latent_calendar) -> None:
    # No segment names on the model: keep the Component N titles
    titles = get_plot_titles(mock_latent_calendar)

    assert titles == [
        f"Component {i}" for i in range(mock_latent_calendar.n_components)
    ]


def test_plot_model_components_uses_segment_names(df_segments) -> None:
    model = DummyModel.from_segments(df_segments)
    titles = get_plot_titles(model)

    assert titles == ["Mornings", "Evenings"]


def test_plot_model_components_titles_override(df_segments) -> None:
    model = DummyModel.from_segments(df_segments)
    titles = get_plot_titles(model, titles={0: "Custom"})

    assert titles == ["Custom", "Evenings"]


def test_plot_model_components_titles_fallback_with_subset(df_segments) -> None:
    # Explicit titles only apply to listed components; others keep names
    model = DummyModel.from_segments(df_segments)
    titles = get_plot_titles(model, components=[0], titles={1: "Unused"})

    assert titles == ["Mornings"]
