[![Weather and climate foundation models](docs/cover.svg)](#collection)

<p align="center">
  <a href="https://arxiv.org/abs/2312.03014"><strong>Survey</strong></a> ·
  <a href="#collection">Browse by topic</a> ·
  <a href="#recent-papers">Recent papers</a> ·
  <a href="#reading-paths">Reading paths</a> ·
  <a href="docs/catalog.csv">Full index</a> ·
  <a href="#citation">Cite</a>
</p>

Explore **401 papers** and **74 datasets and benchmarks** for weather forecasting and climate modeling. [Download the CSV](https://raw.githubusercontent.com/shengchaochen82/Awesome-Foundation-Models-for-Weather-and-Climate/main/docs/catalog.csv) to filter by venue, year, publication status or available resources.

<!-- resource-counts -->
<p align="center"><strong>264</strong> with code &nbsp;·&nbsp; <strong>146</strong> with data &nbsp;·&nbsp; <strong>118</strong> with weights &nbsp;·&nbsp; <strong>28</strong> with inference scripts</p>
<!-- /resource-counts -->

## Collection

| Research area | Jump to a topic |
| :--- | :--- |
| **[Foundation models and global forecasts](docs/models.md)**<br>84 papers | [Pretraining](docs/models.md#generalist-and-pretrained-models) · [Global forecasts](docs/models.md#global-weather-forecasts) · [Assimilation](docs/models.md#observations-and-data-assimilation) · [Hybrid models](docs/models.md#physics-and-hybrid-forecasting) · [Ensembles and subseasonal forecasts](docs/models.md#ensemble-and-subseasonal-forecasts) · [Climate simulation](docs/models.md#climate-and-coupled-earth-system-models) |
| **[Forecasting and downscaling](docs/forecasting.md)**<br>136 papers | [Nowcasting](docs/forecasting.md#precipitation-nowcasting) · [Regional forecasts](docs/forecasting.md#regional-weather-and-extreme-events) · [Downscaling](docs/forecasting.md#downscaling-and-ensembles) · [Satellite and solar](docs/forecasting.md#satellite-and-solar-forecasting) · [Ocean and temperature](docs/forecasting.md#ocean-and-temperature-prediction) · [Generative models](docs/forecasting.md#generative-climate-modeling) · [Foundational methods](docs/forecasting.md#foundational-methods) |
| **[Oceans, ice and hydrology](docs/earth.md)**<br>55 papers | [Global ocean](docs/earth.md#global-ocean-forecasts) · [Marine heatwaves and waves](docs/earth.md#marine-heatwaves-and-waves) · [Sea ice and glaciers](docs/earth.md#sea-ice-and-glaciers) · [Streamflow and floods](docs/earth.md#streamflow-and-floods) · [Land and ecosystems](docs/earth.md#land-surface-and-ecosystems) |
| **[Applications and evaluation](docs/applications.md)**<br>126 papers | [Weather stations](docs/applications.md#stations-and-adaptation) · [Regional graphs](docs/applications.md#graphs-and-regional-forecasts) · [Extremes](docs/applications.md#extremes-and-forecast-verification) · [Seasonal forecasts](docs/applications.md#seasonal-forecasting-and-climate) · [Energy](docs/applications.md#weather-and-energy) · [Air quality](docs/applications.md#air-quality-and-atmospheric-chemistry) · [Multimodal models](docs/applications.md#multimodal-models-and-weather-reports) · [Climate text](docs/applications.md#climate-text-and-policy) · [Surveys](docs/applications.md#surveys-and-perspectives) |
| **[Datasets and benchmarks](docs/datasets.md)**<br>74 resources | [Reanalysis](docs/datasets.md#reanalysis-and-climate-simulations) · [Forecasts](docs/datasets.md#weather-and-ocean-forecasts) · [Station data](docs/datasets.md#weather-stations) · [Precipitation](docs/datasets.md#precipitation-and-nowcasting) · [Extremes and land](docs/datasets.md#extreme-events-and-land-surface) · [Climate projections](docs/datasets.md#climate-projections-and-emulation) · [Language and vision](docs/datasets.md#text-and-multimodal-benchmarks) |

[How to read the tables](#reading-the-tables) · [Suggest a paper](#contributing)

## Recent papers

Selected work from **2026**. Entries marked *arXiv* are preprints.

| Paper and venue | Research focus and resources |
|:---|:---|
| **[WeatherPEFT](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4e6219cc3913fd508dbd7f3f6d90cd4e-Abstract-Conference.html)**<br>ICLR | Adapt weather models to new tasks with dynamic prompts<br>[Code](https://github.com/ShileiCao/WeatherPEFT) |
| **[WEATHER-5K](https://proceedings.mlr.press/v306/han26v.html)**<br>ICML | Test forecasts against station observations worldwide<br>[Code](https://github.com/taohan10200/WEATHER-5K) · [Data](https://github.com/taohan10200/WEATHER-5K#usage) |
| **[AIFS-CRPS](https://www.nature.com/articles/s44387-026-00073-7)**<br>npj Artificial Intelligence | Train ensembles with the continuous ranked probability score<br>[Inference](https://huggingface.co/ecmwf/aifs-ens-1.0/blob/main/run_AIFS_ENS_v1.ipynb) · [Weights](https://huggingface.co/ecmwf/aifs-ens-1.0) |
| **[HiRO-ACE](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026MS005870)**<br>JAMES | Downscale precipitation from 100 km to 3 km with diffusion<br>[Code](https://github.com/ai2cm/ace) · [Sample data](https://huggingface.co/allenai/HiRO-ACE/tree/main/initial_conditions) · [Weights](https://huggingface.co/allenai/HiRO-ACE) |
| **[EarthAlign](https://arxiv.org/abs/2610.14624)**<br>*arXiv* | Pair 63 ERA5 variables with descriptions of weather events<br>[Code](https://github.com/mbzuai-oryx/EarthAlign) · [Data](https://huggingface.co/datasets/MBZUAI/EarthAlign) · [Weights](https://huggingface.co/datasets/MBZUAI/EarthAlign/tree/main/MeteoLIP) |
| **[WeatherNext 3](https://arxiv.org/abs/2609.03582)**<br>*arXiv* | Update global forecasts hourly with satellite observations<br>[Data](https://developers.google.com/weathernext/guides/access-forecast) · [Project](https://deepmind.google/science/weathernext/) |
| **[ESFM](https://arxiv.org/abs/2605.00850)**<br>*arXiv* | Combine station and satellite records with gaps in coverage<br>[Code](https://github.com/swiss-ai/ESFM) · [Weights](https://huggingface.co/ESFM/models) · [Project](https://swiss-ai.github.io/ESFM/) |
| **[Extreme Weather Bench](https://arxiv.org/abs/2605.01126)**<br>*arXiv* | Evaluate forecasts for individual high-impact events<br>[Code](https://github.com/brightbandtech/ExtremeWeatherBench) · [Data subset](https://app.earthmover.io/marketplace/6969541cb7bd57a837d648c8) · [Figures](https://github.com/amymcgovern/extreme-weather-bench-paper) |

## Reading paths

**Forecast at a weather station**<br>
Compare [station datasets](docs/datasets.md#weather-stations), then explore [MetePFL](https://github.com/shengchaochen82/MetePFL) for federated prompts, [FedPoD](https://github.com/shengchaochen82/FedPoD) for geographic constraints and [LM-Weather](https://github.com/shengchaochen82/LM-Weather) for on-device adaptation.

**Evaluate a global forecast**<br>
Choose a [deterministic model](docs/models.md#global-weather-forecasts) or an [ensemble](docs/models.md#ensemble-and-subseasonal-forecasts). Use [WeatherBench 2 and WeatherBench-X](docs/datasets.md#weather-and-ocean-forecasts) to compare skill, then check [extreme events](docs/applications.md#extremes-and-forecast-verification) separately.

**Model long-term climate**<br>
Compare [atmosphere and ocean emulators](docs/models.md#climate-and-coupled-earth-system-models). Explore [ClimateBench and ClimateSet](docs/datasets.md#climate-projections-and-emulation) to study responses to different emissions scenarios.

## Reading the tables

- **Venue and year** identify the cited edition. The issue year can differ from the online publication date. Workshop papers and accepted papers awaiting proceedings have separate labels.
- **arXiv** in the venue column marks a preprint. Under resources it links to another version of the paper. **PDF** and **Full text** open the paper itself.
- **Code**, **Data**, **Weights** and **Inference** indicate what each link provides. A single archive can cover several categories. We label sample data, third-party code and model components separately. Some sites require sign-in.
- **—** means we could not verify a separate resource.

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

[Suggest a paper or report a correction](https://github.com/shengchaochen82/Awesome-Foundation-Models-for-Weather-and-Climate/issues/new). Include the title, venue, year and links to the paper and any public resources.

<details>
<summary>Update the collection in a pull request</summary>

The [catalog check](https://github.com/shengchaochen82/Awesome-Foundation-Models-for-Weather-and-Climate/actions/workflows/catalog.yml) runs on pull requests and pushes to `main`. It checks table formatting, year order, duplicate titles and references, and whether the CSV and README counts match the topic pages.

1. Add the paper to the closest topic in descending year order. If a preprint now has a published version, update its existing row.
2. Link the title to the publication. Add official code, data or weights where available and label third-party resources.
3. Rebuild the [CSV index](docs/catalog.csv) and README counts, then check that both match the tables.

```bash
python3 scripts/catalog.py
python3 scripts/catalog.py --check
```

</details>

For survey collaborations, contact [Shengchao Chen](mailto:shengchao.chen.uts@gmail.com).

## Citation

This collection accompanies [*Foundation Models for Weather and Climate Data Understanding: A Comprehensive Survey*](https://arxiv.org/abs/2312.03014) by Shengchao Chen, Guodong Long, Jing Jiang, Dikai Liu and Chengqi Zhang.

<details>
<summary>Copy BibTeX</summary>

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
