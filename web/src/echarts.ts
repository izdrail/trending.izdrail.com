// Shared modular ECharts instance (keeps the bundle small vs. full 'echarts' import).
import * as echarts from 'echarts/core';
import { LineChart, BarChart, TreemapChart, MapChart, CandlestickChart, RadarChart } from 'echarts/charts';
import {
  GridComponent, TooltipComponent, LegendComponent, VisualMapComponent, MarkPointComponent, DataZoomComponent, RadarComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';

echarts.use([
  LineChart, BarChart, TreemapChart, MapChart, CandlestickChart, RadarChart,
  GridComponent, TooltipComponent, LegendComponent, VisualMapComponent, MarkPointComponent,
  CanvasRenderer,
]);

export default echarts;
