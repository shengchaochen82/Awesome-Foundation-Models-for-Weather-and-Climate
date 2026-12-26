![Awesome Weather and Climate Foundation Models](docs/cover.svg)

<p align="center">
  <a href="https://arxiv.org/abs/2312.03014"><strong>Survey</strong></a> ·
  <a href="#recent-papers">Recent papers</a> ·
  <a href="docs/catalog.csv">Full index</a> ·
  <a href="#reading-the-tables">Venue guide</a> ·
  <a href="#citation">Cite</a>
</p>

Explore **401 papers** and **73 datasets and benchmarks** for weather forecasting and climate modeling. Browse by topic below or [download the CSV index](https://raw.githubusercontent.com/shengchaochen82/Awesome-Foundation-Models-for-Weather-and-Climate/main/docs/catalog.csv) to filter by year, venue, publication status or available resources.

## Collection

| Browse | Jump to a topic |
|:---|:---|
| **[Foundation models and global forecasts](docs/models.md)**<br>84 papers | [Pretraining](docs/models.md#generalist-and-pretrained-models) · [Assimilation](docs/models.md#observations-and-data-assimilation) · [Ensembles](docs/models.md#ensemble-and-subseasonal-forecasts) · [Climate simulation](docs/models.md#climate-and-coupled-earth-system-models) |
| **[Forecasting and downscaling](docs/forecasting.md)**<br>136 papers | [Nowcasting](docs/forecasting.md#precipitation-nowcasting) · [Downscaling](docs/forecasting.md#downscaling-and-ensembles) · [Satellite and solar](docs/forecasting.md#satellite-and-solar-forecasting) · [Regional forecasts](docs/forecasting.md#regional-weather-and-extreme-events) |
| **[Oceans, ice and hydrology](docs/earth.md)**<br>55 papers | [Ocean forecasts](docs/earth.md#global-ocean-forecasts) · [Ice](docs/earth.md#sea-ice-and-glaciers) · [Floods](docs/earth.md#streamflow-and-floods) · [Land surface](docs/earth.md#land-surface-and-ecosystems) |
| **[Applications and evaluation](docs/applications.md)**<br>126 papers | [Weather stations](docs/applications.md#stations-and-adaptation) · [Extremes](docs/applications.md#extremes-and-forecast-verification) · [Multimodal models](docs/applications.md#multimodal-models-and-weather-reports) · [Climate text](docs/applications.md#climate-text-and-policy) |
| **[Datasets and benchmarks](docs/datasets.md)**<br>73 resources | [Reanalysis](docs/datasets.md#reanalysis-and-climate-simulations) · [Forecasts](docs/datasets.md#weather-and-ocean-forecasts) · [Station data](docs/datasets.md#weather-stations) · [Climate projections](docs/datasets.md#climate-projections-and-emulation) |

[Surveys and perspectives](docs/applications.md#surveys-and-perspectives) · [Weather and energy](docs/applications.md#weather-and-energy) · [Air quality](docs/applications.md#air-quality-and-atmospheric-chemistry) · [Hybrid models](docs/models.md#physics-and-hybrid-forecasting)

## Recent papers

Selected papers from 2026. Entries marked *arXiv* are preprints.

| Paper | Research focus and resources |
|:---|:---|
| **[WeatherPEFT](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4e6219cc3913fd508dbd7f3f6d90cd4e-Abstract-Conference.html)**<br>ICLR | Adapting weather models to new tasks with dynamic prompts<br>[Code](https://github.com/ShileiCao/WeatherPEFT) |
| **[WEATHER-5K](https://proceedings.mlr.press/v306/han26v.html)**<br>ICML | Benchmarking forecasts against observations from weather stations worldwide<br>[Code](https://github.com/taohan10200/WEATHER-5K) · [Data](https://github.com/taohan10200/WEATHER-5K#usage) |
| **[AIFS-CRPS](https://www.nature.com/articles/s44387-026-00073-7)**<br>npj Artificial Intelligence | Training ensemble models with the continuous ranked probability score<br>[Inference](https://huggingface.co/ecmwf/aifs-ens-1.0/blob/main/run_AIFS_ENS_v1.ipynb) · [Weights](https://huggingface.co/ecmwf/aifs-ens-1.0) |
| **[HiRO-ACE](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026MS005870)**<br>JAMES | Downscaling precipitation from 100 km to 3 km with a diffusion model<br>[Code](https://github.com/ai2cm/ace) · [Sample data](https://huggingface.co/allenai/HiRO-ACE/tree/main/initial_conditions) · [Weights](https://huggingface.co/allenai/HiRO-ACE) |
| **[EarthAlign](https://arxiv.org/abs/2610.14624)**<br>*arXiv* | Pairing 63 ERA5 variables with text descriptions of weather events<br>[Code](https://github.com/mbzuai-oryx/EarthAlign) · [Data](https://huggingface.co/datasets/MBZUAI/EarthAlign) · [Weights](https://huggingface.co/datasets/MBZUAI/EarthAlign/tree/main/MeteoLIP) |
| **[WeatherNext 3](https://arxiv.org/abs/2609.03582)**<br>*arXiv* | Updating global forecasts hourly with satellite observations<br>[Data](https://developers.google.com/weathernext/guides/access-forecast) · [Project](https://deepmind.google/science/weathernext/) |
| **[ESFM](https://arxiv.org/abs/2605.00850)**<br>*arXiv* | Combining station and satellite observations with gaps in coverage<br>[Code](https://github.com/swiss-ai/ESFM) · [Weights](https://huggingface.co/ESFM/models) · [Project](https://swiss-ai.github.io/ESFM/) |
| **[Extreme Weather Bench](https://arxiv.org/abs/2605.01126)**<br>*arXiv* | Evaluating forecasts of individual high-impact weather events<br>[Code](https://github.com/brightbandtech/ExtremeWeatherBench) · [Data subset](https://app.earthmover.io/marketplace/6969541cb7bd57a837d648c8) · [Figures](https://github.com/amymcgovern/extreme-weather-bench-paper) |

## Reading paths

- **Forecasting at weather stations.** Start with [MetePFL](https://github.com/shengchaochen82/MetePFL) for federated prompt learning, [FedPoD](https://github.com/shengchaochen82/FedPoD) for geographic constraints and [LM-Weather](https://github.com/shengchaochen82/LM-Weather) for on-device adaptation. Compare [station datasets](docs/datasets.md#weather-stations) before choosing a benchmark.
- **Evaluating a global forecast.** Choose a [deterministic model](docs/models.md#global-weather-forecasts) or an [ensemble](docs/models.md#ensemble-and-subseasonal-forecasts), then use [WeatherBench 2 and WeatherBench-X](docs/datasets.md#weather-and-ocean-forecasts) to compare predictions. Check [extreme events](docs/applications.md#extremes-and-forecast-verification) separately from average forecast skill.
- **Modeling long-term climate.** Compare [atmosphere and ocean emulators](docs/models.md#climate-and-coupled-earth-system-models), then explore [ClimateBench and ClimateSet](docs/datasets.md#climate-projections-and-emulation) for experiments with different emissions scenarios.

## Reading the tables

- **Venue and year** refer to the cited edition. A journal issue can appear in a later year than its online release. Workshop names distinguish workshop papers from the main conference. An *accepted* label marks a paper awaiting proceedings.
- **Code**, **Inference**, **Data** and **Weights** link to the corresponding resources. Some archives contain several of these. Sample data, third-party implementations and model components are labeled separately. Some providers require an account to access files.
- **arXiv** in the venue column indicates a preprint. In the resources column it links to an alternative version of a published paper. **PDF** and **Full text** link to the paper itself. A dash means we could not verify a separate resource.

<details>
<summary>Journal abbreviations</summary>

- **AIES** — Artificial Intelligence for the Earth Systems
- **BAMS** — Bulletin of the American Meteorological Society
- **ESSD** — Earth System Science Data
- **HESS** — Hydrology and Earth System Sciences
- **IEEE GRSL** — IEEE Geoscience and Remote Sensing Letters
- **IEEE JSTARS** — IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing
- **IEEE TGRS** — IEEE Transactions on Geoscience and Remote Sensing
- **IEEE TKDE** — IEEE Transactions on Knowledge and Data Engineering
- **IEEE TNNLS** — IEEE Transactions on Neural Networks and Learning Systems
- **IEEE TPAMI** — IEEE Transactions on Pattern Analysis and Machine Intelligence
- **JAMES** — Journal of Advances in Modeling Earth Systems
- **JGR** — Journal of Geophysical Research
- **QJRMS** — Quarterly Journal of the Royal Meteorological Society

</details>

## Contributing

[Open an issue](https://github.com/shengchaochen82/Awesome-Foundation-Models-for-Weather-and-Climate/issues/new) to report an error or suggest a paper. For a pull request, add one row to the relevant topic with the title, publication link, venue and year in separate columns. Keep each topic in descending year order. Include official code, data or weights when available. If a preprint has since been published, update the existing row. Run `python3 scripts/catalog.py` to refresh the [CSV index](docs/catalog.csv) and counts. Use `python3 scripts/catalog.py --check` to validate the tables without changing files.

For survey collaborations, contact [Shengchao Chen](mailto:shengchao.chen.uts@gmail.com).

## Citation

This collection accompanies [*Foundation Models for Weather and Climate Data Understanding: A Comprehensive Survey*](https://arxiv.org/abs/2312.03014) by Shengchao Chen, Guodong Long, Jing Jiang, Dikai Liu and Chengqi Zhang.

<details>
<summary>Show BibTeX</summary>

```bibtex
@article{chen2023foundation,
  title={Foundation Models for Weather and Climate Data Understanding:
         A Comprehensive Survey},
  author={Chen, Shengchao and Long, Guodong and Jiang, Jing
          and Liu, Dikai and Zhang, Chengqi},
  journal={arXiv preprint arXiv:2312.03014},
  year={2023}
}
```

</details>

[Back to the collection](#collection) · [Contribute](#contributing) · [Star history](https://star-history.com/#shengchaochen82/Awesome-Foundation-Models-for-Weather-and-Climate&Date)
