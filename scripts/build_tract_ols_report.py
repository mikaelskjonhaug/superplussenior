import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import correlation, linear_regression

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / 'outputs/tract_ols'
REPORT_FILENAME = 'san-francisco-bus-service-ols-report.pdf'

INK = HexColor('#142936')
MUTED = HexColor('#425A67')
TEAL = HexColor('#126C79')
RUST = HexColor('#A44327')
GRID = HexColor('#DEE6E8')
PALE = HexColor('#ECF5F5')
WHITE = HexColor('#FFFFFF')
PAGE_W, PAGE_H = letter
MARGIN = 48
WIDTH = PAGE_W - 2 * MARGIN
FREQUENCY = 'observed_arrivals_per_stop_per_day'
PUNCTUALITY = 'on_time_pct'
INCOME = 'median_household_income'
POVERTY = 'poverty_rate'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def paragraph(c, content, y, x=MARGIN, width=WIDTH, size=10.4, leading=14.4, color=INK):
    style = ParagraphStyle('report', fontName='Report', fontSize=size, leading=leading, textColor=color, alignment=TA_LEFT)
    p = Paragraph(content, style)
    _, height = p.wrap(width, PAGE_H)
    p.drawOn(c, x, y - height)
    return y - height


def text(c, content, x, y, size=10, font='Report', color=INK):
    c.setFont(font, size)
    c.setFillColor(color)
    c.drawString(x, y, content)


def heading(c, content, y):
    text(c, content, MARGIN, y, 13, 'Report Bold')
    return y - 11


def rule(c, y):
    c.setStrokeColor(GRID)
    c.setLineWidth(.7)
    c.line(MARGIN, y, PAGE_W - MARGIN, y)


def footer(c, page):
    rule(c, 39)
    text(c, 'SAN FRANCISCO  /  MUNI BUS AND TROLLEYBUS', MARGIN, 24, 8, color=MUTED)
    c.setFont('Report', 8)
    c.drawRightString(PAGE_W - MARGIN, 24, f'{page} / 3')
    c.showPage()


def section(c, title, subtitle):
    text(c, title, MARGIN, 735, 28, 'Report Bold')
    return paragraph(c, subtitle, 711, size=11, leading=15, color=MUTED)


def source(name, url):
    return f'<link href="{url}" color="#126C79"><u>{name}</u></link>'


def data_page(c):
    text(c, 'San Francisco bus service', MARGIN, 733, 30, 'Report Bold')
    text(c, 'and socioeconomic status', MARGIN, 696, 30, 'Report Bold')
    paragraph(c, 'Census tract analysis of Muni frequency and punctuality', 673, size=12, color=MUTED)

    c.setFillColor(PALE)
    c.rect(MARGIN, 581, WIDTH, 61, fill=1, stroke=0)
    paragraph(c, '<b>Income and poverty explained about 2% of the variation in each outcome.</b> '
                 'OLS and the nonlinear models offered little predictive value in held-out areas.',
              626, x=MARGIN + 12, width=WIDTH - 24, size=11, leading=15)

    y = heading(c, 'Geography and service records', 554)
    y = paragraph(c, 'Stop coordinates from historical 511 SF Bay observations were assigned directly to 2024 Census '
                     'tract polygons assembled from TIGER/Line block groups. Tracts provide more local detail than ZIP '
                     'codes and match the geography of the socioeconomic estimates. The route filter keeps Muni buses '
                     'and trolleybuses. The pipeline removes records flagged as skipped or cancelled and requires a mapped '
                     'stop and a valid observed arrival to count a record.', y)
    y = heading(c, 'Why observations were screened', y - 26)
    y = paragraph(c, 'The starting grid had <b>13,420 tract-months</b> across 244 tracts and 55 months '
                     '(March 2022 through September 2026). A tract-month needed at least 20 observed service days, '
                     'an observed stop, and an arrival with a scheduled time. The pipeline divided each month’s citywide '
                     'arrivals by the median observed service-day count across tracts. That daily rate had to reach 70% of '
                     'the median daily rate among months with at least 20 days by that measure. These filters reduce '
                     'the risk of mistaking sparse archive coverage for sparse service.', y)
    y = paragraph(c, '<b>11,845 tract-months</b> passed across 237 tracts and 50 months. The five excluded months '
                     'were February 2023 and November 2024 through February 2025. One of the 237 tracts lacked '
                     'complete socioeconomic data, leaving <b>236 tracts</b> for modeling.', y - 7)
    y = heading(c, 'How poverty and income were measured', y - 26)
    y = paragraph(c, 'Both predictors use the U.S. Census Bureau’s <b>2020-2024 American Community Survey '
                     '(ACS) 5-year estimates</b>. For each tract, poverty rate is <b>100 × B17001_002E ÷ '
                     'B17001_001E</b>, or the estimated number of people below the federal poverty threshold '
                     'divided by the population for whom poverty status was determined. Rates with no usable '
                     'denominator were treated as missing.', y)
    y = paragraph(c, 'Median household income comes from <b>B19013_001E</b> in 2024 dollars. For six tracts '
                     'with unpublished medians, the pipeline summed block-group household income brackets and '
                     'interpolated within the bracket containing the median. Four tracts without usable estimates '
                     'remained missing. The findings were similar using only published ACS medians.', y - 7)
    y = paragraph(c, 'Sources &nbsp; ' + source('ACS summary files', 'https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData/') + ' · '
                  + source('B17001 poverty', 'https://api.census.gov/data/2024/acs/acs5/groups/B17001.html') + ' · '
                  + source('B19013 income', 'https://api.census.gov/data/2024/acs/acs5/groups/B19013.html') + ' · '
                  + source('511 SF Bay', 'https://511.org/open-data/transit') + ' · '
                  + source('Tract pipeline', 'https://mikaelskjonhaug.github.io/superplussenior/#methods'),
                  y - 13, size=8.4, leading=12, color=MUTED)
    assert y > 51, y
    footer(c, 1)


def scatter(c, data, predictor, outcome, x, top):
    is_income = predictor == INCOME
    is_frequency = outcome == FREQUENCY
    x_values = [float(row[predictor]) / (1000 if is_income else 1) for row in data]
    y_values = [float(row[outcome]) for row in data]
    slope, intercept = linear_regression(x_values, y_values)
    r2 = correlation(x_values, y_values) ** 2
    x_min, x_max = (-3, 260) if is_income else (-2, 81)
    y_min, y_max = (0, 365) if is_frequency else (30, 70)
    x_ticks = [0, 50, 100, 150, 200, 250] if is_income else [0, 20, 40, 60, 80]
    y_ticks = [0, 100, 200, 300] if is_frequency else [30, 40, 50, 60, 70]
    x_axis = 'Median household income ($1,000s)' if is_income else 'Population below poverty (%)'
    y_axis = 'Arrivals per observed stop-day' if is_frequency else 'On-time arrivals (%)'
    title = 'Frequency' if is_frequency else 'Punctuality'
    w, h = 193, 132
    bottom = top - h

    def px(value):
        return x + (value - x_min) / (x_max - x_min) * w

    def py(value):
        return bottom + (value - y_min) / (y_max - y_min) * h

    text(c, title, x, top + 12, 10, 'Report Bold')
    c.setFillColor(MUTED)
    c.setFont('Report', 9)
    c.drawRightString(x + w, top + 12, f'R² = {r2:.3f}')
    for tick in y_ticks:
        c.setStrokeColor(GRID)
        c.setLineWidth(.5)
        c.line(x, py(tick), x + w, py(tick))
        c.setFillColor(MUTED)
        c.setFont('Report', 8)
        c.drawRightString(x - 5, py(tick) - 2.6, str(tick))
    for tick in x_ticks:
        c.drawCentredString(px(tick), bottom - 11, str(tick))
    c.setStrokeColor(MUTED)
    c.setLineWidth(.55)
    c.lines([(x, bottom, x + w, bottom), (x, bottom, x, top)])
    c.setFont('Report', 8.5)
    c.drawCentredString(x + w / 2, bottom - 25, x_axis)
    c.saveState()
    c.translate(x - 28, bottom + h / 2)
    c.rotate(90)
    c.drawCentredString(0, 0, y_axis)
    c.restoreState()
    c.saveState()
    c.setFillColor(TEAL)
    c.setFillAlpha(.47)
    for a, b in zip(x_values, y_values):
        assert x_min <= a <= x_max and y_min <= b <= y_max, (a, b)
        c.circle(px(a), py(b), 1.65, stroke=0, fill=1)
    c.restoreState()
    c.setStrokeColor(RUST)
    c.setLineWidth(1.65)
    lo, hi = min(x_values), max(x_values)
    c.line(px(lo), py(intercept + slope * lo), px(hi), py(intercept + slope * hi))
    return r2


def figure_page(c, data, single_predictor):
    section(c, 'What the scatter plots show', 'Each dot is one tract. Each line is an unadjusted OLS fit for the predictor on that axis.')
    for predictor, top in [(INCOME, 637), (POVERTY, 429)]:
        for outcome, x in [(FREQUENCY, 93), (PUNCTUALITY, 359)]:
            r2 = scatter(c, data, predictor, outcome, x, top)
            assert isclose(r2, single_predictor[outcome, predictor], rel_tol=1e-10)

    y = heading(c, 'How the outcomes were calculated', 239)
    y = paragraph(c, '<b>Frequency.</b> Total observed arrivals divided by total observed stop-days. For each '
                     'month, stop-days are observed stops multiplied by observed service days. '
                     '<b>Punctuality.</b> On-time arrivals divided by arrivals with a scheduled time, multiplied by 100. '
                     'The study applies SFMTA’s schedule-adherence window of one minute early to four minutes late. '
                     'Pooling counts and denominators gives more weight to months with more observations.', y)
    y = heading(c, 'Which socioeconomic measure had the stronger relationship?', y - 23)
    y = paragraph(c, 'Income had the stronger raw correlation with frequency (Pearson <b>r = −0.15</b>). '
                     'Poverty had the stronger raw correlation with punctuality (<b>r = −0.14</b>). '
                     'Their individual 95% HC3 intervals included zero when both predictors were in the model.', y)
    y = paragraph(c, 'Source &nbsp; ' + source('SFMTA Short Range Transit Plan, schedule-adherence window', 'https://www.sfmta.com/media/20697/download?inline=#page=50'),
                  y - 12, size=8.4, leading=12, color=MUTED)
    assert y > 51, y
    footer(c, 2)


def error_table(c, prediction, top):
    row_height = 23
    c.setFillColor(TEAL)
    c.rect(MARGIN, top - row_height, WIDTH, row_height, fill=1, stroke=0)
    text(c, 'Model', MARGIN + 9, top - 15, 9.5, 'Report Bold', WHITE)
    c.setFont('Report Bold', 9.5)
    c.drawRightString(406, top - 15, 'Frequency RMSE')
    c.drawRightString(553, top - 15, 'Punctuality RMSE')
    names = [
        ('training_mean', 'Training-area average'), ('ols', 'Ordinary least squares'),
        ('quadratic', 'Quadratic regression'), ('additive_splines', 'Spline regression'),
        ('radial_kernel', 'Nonlinear kernel regression'),
    ]
    for index, (model, label) in enumerate(names, 1):
        row_top = top - row_height * index
        if index % 2:
            c.setFillColor(PALE)
            c.rect(MARGIN, row_top - row_height, WIDTH, row_height, fill=1, stroke=0)
        text(c, label, MARGIN + 9, row_top - 15, 9.6, 'Report Bold' if index == 1 else 'Report')
        c.setFont('Report', 9.6)
        c.drawRightString(406, row_top - 15, f'{prediction[FREQUENCY, model]:.2f}')
        c.drawRightString(553, row_top - 15, f'{prediction[PUNCTUALITY, model]:.2f}')
    return top - row_height * (len(names) + 1)


def validation_page(c, prediction, joint):
    y = section(c, 'Can OLS predict service?', 'Prediction error in geographic holdouts')
    y = heading(c, 'Model and validation', y - 25)
    y = paragraph(c, 'The main OLS models fit each outcome to an intercept, median household income and poverty rate. '
                     'The tract is the unit of analysis and each tract receives equal weight. '
                     'Using one pooled outcome per tract avoids treating the same ACS estimate as 50 separate observations. '
                     'OLS models the mean as a sum of linear terms. HC3 intervals allow uneven error variance.', y)
    y = paragraph(c, 'The two predictors jointly explained <b>' + f'{100 * joint[FREQUENCY]:.1f}%</b> of frequency variation and '
                     f'<b>{100 * joint[PUNCTUALITY]:.1f}%</b> of punctuality variation in the fitted sample. '
                     'As a check on generalization, we held out five geographic groups in turn. The same tracts '
                     'and splits were used for every model, and nonlinear settings were chosen within the training areas.', y - 7)
    y = error_table(c, prediction, y - 14)
    y = paragraph(c, 'Root mean squared error (RMSE), pooled across the five test areas. Units are arrivals per '
                     'observed stop-day for frequency and percentage points for punctuality. Lower is better.',
                  y - 7, size=8.5, leading=11.4, color=MUTED)
    y = heading(c, 'Why the model is weak for prediction', y - 23)
    y = paragraph(c, 'Low R² alone cannot diagnose curvature. The flexible models could capture curves, and the kernel '
                     'model could capture interactions. '
                     'None beat the training average on either outcome. OLS was effectively tied with the average for '
                     'punctuality. When the geographic boundaries were redrawn, the training average had the lowest '
                     'error for both outcomes. The evidence supports using the average as the predictive baseline with these inputs.', y)
    y = paragraph(c, 'Adding 10-minute-service population coverage as a sensitivity check left the income and poverty intervals '
                     'spanning zero for both outcomes. '
                     'HC3 intervals still rely on independent tract errors and the models use ACS estimates without '
                     'propagating their survey uncertainty. Frequency measures service at observed stops, while '
                     'place-based access and gaps in service require separate measures. These limits constrain '
                     'what the models can tell us about transit equity.', y - 7)
    y = paragraph(c, 'Reproduce from the census-tract-pipeline branch with '
                     '<b>scripts/analyze_tract_ols.py</b> and <b>scripts/validate_socioeconomic_predictions.py</b>.',
                  y - 12, size=8.5, leading=11.4, color=MUTED)
    assert y > 51, y
    footer(c, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--output', type=Path, help=f'Defaults to {REPORT_FILENAME} in the results folder.')
    args = parser.parse_args()
    destination = args.output or args.results_dir / REPORT_FILENAME

    font_dir = Path(reportlab.__file__).resolve().parent / 'fonts'
    pdfmetrics.registerFont(TTFont('Report', font_dir / 'Vera.ttf'))
    pdfmetrics.registerFont(TTFont('Report Bold', font_dir / 'VeraBd.ttf'))
    pdfmetrics.registerFontFamily('Report', normal='Report', bold='Report Bold')

    data = [row for row in read_csv(args.results_dir / 'tract-inputs.csv')
            if all(row[key] for key in (INCOME, POVERTY, FREQUENCY, PUNCTUALITY))]
    assert len(data) == 236
    fits = read_csv(args.results_dir / 'socioeconomic-fit.csv')
    joint = {row['outcome']: float(row['r_squared']) for row in fits if row['model'] == 'income_and_poverty'}
    single_predictor = {
        (row['outcome'], predictor): float(row['r_squared'])
        for predictor, model in [(INCOME, 'income_only'), (POVERTY, 'poverty_only')]
        for row in fits if row['model'] == model
    }
    predictions = {(row['outcome'], row['model']): float(row['rmse'])
                   for row in read_csv(args.results_dir / 'tract-prediction-validation.csv')
                   if row['partition'] == 'original_areas' and row['area'] == 'all'}
    destination.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(destination), pagesize=letter)
    c.setTitle('San Francisco bus service and socioeconomic status')
    c.setSubject('Census tract OLS and prediction validation')
    data_page(c)
    figure_page(c, data, single_predictor)
    validation_page(c, predictions, joint)
    c.save()


if __name__ == '__main__':
    main()
