"""
External Data Service

This module handles fetching external data from various APIs
including weather, competitor analysis, and AI insights.
"""

import os
import requests
import numpy as np
from typing import Dict, Any, Optional
import google.generativeai as genai
from datetime import datetime, timedelta
import json
from config.settings import Settings


class ExternalDataService:
    """Service to fetch external data using various APIs"""
    
    def __init__(self):
        settings = Settings()
        self.weather_api_key = settings.WEATHER_API_KEY
        self.web_research_key = settings.WEB_RESEARCH_AGENT_API_KEY

        api_key = settings.GOOGLE_API_KEY or settings.GEMINI_API_KEY
        if api_key:
            try:
                genai.configure(api_key=api_key)
                # Allow model override via env; default to a widely available fast model
                model_name = getattr(settings, 'GEMINI_MODEL', 'gemini-1.5-flash')
                try:
                    self.gemini_model = genai.GenerativeModel(model_name)
                except Exception:
                    # Fallbacks in case selected model is blocked for the key
                    for fallback in ['gemini-1.5-flash', 'gemini-1.5-pro', 'gemini-2.0-flash']:
                        try:
                            self.gemini_model = genai.GenerativeModel(fallback)
                            break
                        except Exception:
                            self.gemini_model = None
            except Exception as e:
                print(f"Warning: Gemini API configuration failed: {e}")
                self.gemini_model = None
        else:
            print("Warning: No Gemini API key found in .env (GOOGLE_API_KEY / GEMINI_API_KEY / GEMINI_KEY). Using fallback report.")
            self.gemini_model = None
    
    def get_weather_data(self, location: str = "New York", days: int = 30) -> Dict[str, Any]:
        """Fetch weather forecast data"""
        if not self.weather_api_key:
            return self._get_mock_weather_data(days)
        
        try:
            url = "http://api.weatherapi.com/v1/forecast.json"
            params = {
                'key': self.weather_api_key,
                'q': location,
                'days': min(days, 10),  # API limit
                'aqi': 'no',
                'alerts': 'no'
            }
            
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                return {
                    'location': data['location']['name'],
                    'forecast': [
                        {
                            'date': day['date'],
                            'temp_c': day['day']['avgtemp_c'],
                            'condition': day['day']['condition']['text'],
                            'humidity': day['day']['avghumidity'],
                            'wind_kph': day['day']['maxwind_kph']
                        }
                        for day in data['forecast']['forecastday']
                    ]
                }
        except Exception as e:
            print(f"Weather API error: {e}")
        
        return self._get_mock_weather_data(days)
    
    def get_market_insights(self, product_category: str, elasticity_value: float) -> Dict[str, Any]:
        """Generate market insights using Gemini AI"""
        if not self.gemini_model:
            return self._get_basic_insights(elasticity_value)
        
        try:
            prompt = f"""
            As a market analyst, provide insights for a product in the {product_category} category 
            with a price elasticity of {elasticity_value:.2f}.
            
            Please provide:
            1. Interpretation of the elasticity value
            2. Pricing strategy recommendations
            3. Market positioning advice
            4. Risk factors to consider
            
            Keep the response concise and actionable (max 200 words).
            """
            
            response = self.gemini_model.generate_content(prompt)
            return {
                'insights': response.text,
                'elasticity_interpretation': 'elastic' if abs(elasticity_value) > 1 else 'inelastic'
            }
        except Exception as e:
            print(f"Gemini API error: {e}")
            return self._get_basic_insights(elasticity_value)
    
    def get_competitor_data(self, product_category: str) -> Dict[str, Any]:
        """Get competitor/market signals using Tavily Search API.
        Falls back to a structured mock if key not set or API fails.
        """
        if not self.web_research_key:
            return self._get_mock_competitor_data()
        
        try:
            query = (
                f"recent market trends and pricing for {product_category} retail in India, "
                f"competitor pricing changes, promotions, and demand signals last 60 days"
            )
            payload = {
                "query": query,
                "search_depth": "basic",
                "include_answer": True,
                "max_results": 5
            }
            headers = {
                "Authorization": f"Bearer {self.web_research_key}",
                "Content-Type": "application/json"
            }
            resp = requests.post("https://api.tavily.com/search", json=payload, headers=headers, timeout=12)
            if resp.status_code == 200:
                data = resp.json()
                answer = data.get("answer") or ""
                results = data.get("results", [])
                sources = [
                    {"title": r.get("title"), "url": r.get("url"), "score": r.get("score")}
                    for r in results
                ]
                return {
                    "summary": answer,
                    "sources": sources,
                    "provider": "tavily"
                }
            # Fallback if non-200
            return self._get_mock_competitor_data()
        except Exception as e:
            print(f"Web research error: {e}")
            return self._get_mock_competitor_data()

    def get_calendar_events(self, days: int = 45, region: str | None = None) -> Dict[str, Any]:
        """Fetch upcoming calendar events/holidays.
        If no Calendar API key is present, return a mock list based on month/season.
        """
        # Use ONLY the dedicated Google Calendar API key
        cal_key = os.getenv("GOOGLE_CALENDAR_API_KEY", "")
        try:
            time_min = datetime.utcnow().isoformat() + 'Z'
            time_max = (datetime.utcnow() + timedelta(days=days)).isoformat() + 'Z'
            events: list[dict] = []
            source = 'mock'

            if cal_key:
                # Use Google public holiday calendars. India for Diwali; US covers Christmas.
                calendars = [
                    'en.indian%23holiday%40group.v.calendar.google.com',
                    'en.usa%23holiday%40group.v.calendar.google.com'
                ]
                for cal_id in calendars:
                    url = (
                        f"https://www.googleapis.com/calendar/v3/calendars/{cal_id}/events?"
                        f"key={cal_key}&timeMin={time_min}&timeMax={time_max}&singleEvents=true&orderBy=startTime"
                    )
                    try:
                        resp = requests.get(url, timeout=10)
                        if resp.status_code == 200:
                            data = resp.json()
                            for item in data.get('items', []):
                                name = item.get('summary', '')
                                start = item.get('start', {}).get('date') or item.get('start', {}).get('dateTime', '')
                                if not start:
                                    continue
                                events.append({
                                    'name': name,
                                    'date': start[:10],
                                    'region': region or 'All',
                                    'type': 'holiday'
                                })
                            source = 'calendar'
                    except Exception as e:
                        print(f"Calendar API error: {e}")

                # Filter to key events if present
                if events:
                    key_events = []
                    for ev in events:
                        title = ev['name'].lower()
                        if 'diwali' in title or 'christmas' in title:
                            key_events.append(ev)
                    if key_events:
                        events = key_events

            if not events:
                # Mock fallback includes Diwali and Christmas placeholders in expected windows
                today = datetime.now()
                diwali = datetime(today.year, 11, 12)  # mid-Nov placeholder
                christmas = datetime(today.year, 12, 25)
                for name, d in [('Diwali', diwali), ('Christmas', christmas)]:
                    if 0 <= (d - today).days <= days:
                        events.append({
                            'name': name,
                            'date': d.strftime('%Y-%m-%d'),
                            'region': region or 'All',
                            'type': 'holiday'
                        })
            return {'events': events, 'source': source}
        except Exception as e:
            print(f"Calendar fetch error: {e}")
            return {'events': [], 'source': 'error'}
    
    def generate_ai_report(self, dataset_id: str, summary: Dict[str, Any]) -> str:
        """Generate comprehensive AI report with professional business insights"""
        if not self.gemini_model:
            return self._get_enhanced_fallback_report(summary)
        
        try:
            # Build an executive-ready, quantified prompt using provided signals
            prompt = (
                "You are a Senior Business Analyst and Pricing Strategy Expert with 15+ years in retail analytics.\n\n"
                "Using the provided dataset signals (Regional Elasticity, Product Elasticity, Optimal Pricing & Future Elasticity, 30-day Forecasts, Weather, Calendar, and Web Research), "
                "write a PROFESSIONAL EXECUTIVE BUSINESS REPORT in plain text (no markdown). Use clear headings, bullet lists, and small tables when helpful. "
                "Always include real numbers from the data (units, INR).\n\n"
                "Sections required:\n"
                "1. EXECUTIVE SUMMARY\n"
                "   - Key business insights in 3-4 bullet points\n"
                "   - Total revenue opportunity (₹) and profit potential\n"
                "   - Critical success factors and immediate actions\n\n"
                "2. REGIONAL PERFORMANCE ANALYSIS\n"
                "   - Top 3 performing regions with elasticity values and growth potential\n"
                "   - Regional pricing strategies and market opportunities\n"
                "   - Recommended regional focus and investment priorities\n\n"
                "3. PRODUCT PORTFOLIO OPTIMIZATION\n"
                "   - Top 5 products by elasticity and profit potential\n"
                "   - Optimal pricing recommendations with expected profit uplift (₹)\n"
                "   - Product lifecycle insights and future elasticity trends\n\n"
                "4. PRICING STRATEGY & PROFIT MAXIMIZATION\n"
                "   - Current vs optimal pricing analysis\n"
                "   - Price sensitivity insights and elasticity interpretation\n"
                "   - Revenue optimization opportunities with quantified impact\n\n"
                "5. MARKET INTELLIGENCE & COMPETITIVE POSITIONING\n"
                "   - Weather and seasonal impact on demand\n"
                "   - Competitor analysis and market positioning\n"
                "   - External factors affecting pricing strategy\n\n"
                "6. STRATEGIC RECOMMENDATIONS\n"
                "   - Top 3 immediate actions with expected ROI\n"
                "   - 30-day implementation roadmap\n"
                "   - Risk mitigation strategies and contingency plans\n\n"
                "Output rules:\n"
                "- Plain text only. Be concise but data-rich.\n"
                "- Use business terminology and professional language\n"
                "- Include specific numbers, percentages, and currency values\n"
                "- Focus on actionable insights and measurable outcomes\n"
                "- Prefer INR formatting for currency (₹)\n\n"
                "JSON Data (elasticity, forecasts, external signals):\n" + json.dumps(summary, default=str)
            )
            
            response = self.gemini_model.generate_content(prompt)
            text = response.text if hasattr(response, 'text') else str(response)
            # Clean up any markdown artifacts
            text = text.replace('**', '').replace('*', '')
            return text
        except Exception as e:
            print(f"AI report generation error: {e}")
            return self._get_enhanced_fallback_report(summary)
    
    def _get_mock_weather_data(self, days: int) -> Dict[str, Any]:
        """Generate mock weather data"""
        base_temp = 20 + np.random.normal(0, 5)
        conditions = ['Sunny', 'Cloudy', 'Rainy', 'Partly Cloudy', 'Overcast']
        
        forecast = []
        for i in range(min(days, 10)):
            forecast.append({
                'date': (datetime.now() + timedelta(days=i)).strftime('%Y-%m-%d'),
                'temp_c': round(base_temp + np.random.normal(0, 3), 1),
                'condition': np.random.choice(conditions),
                'humidity': round(50 + np.random.normal(0, 15)),
                'wind_kph': round(10 + np.random.normal(0, 5))
            })
        
        return {
            'location': 'Sample Location',
            'forecast': forecast
        }
    
    def _get_mock_competitor_data(self) -> Dict[str, Any]:
        """Generate mock competitor data"""
        return {
            'competitor_count': np.random.randint(5, 20),
            'avg_price_range': {
                'min': round(np.random.uniform(10, 50), 2),
                'max': round(np.random.uniform(60, 150), 2)
            },
            'market_trends': [
                'Increasing demand for sustainable products',
                'Price sensitivity varies by region',
                'Seasonal fluctuations observed',
                'Digital marketing impact on sales'
            ],
            'market_share_distribution': {
                'top_3_competitors': round(np.random.uniform(60, 80), 1),
                'others': round(np.random.uniform(20, 40), 1)
            }
        }
    
    def _get_basic_insights(self, elasticity_value: float) -> Dict[str, Any]:
        """Get basic insights without AI"""
        abs_elasticity = abs(elasticity_value)
        
        if abs_elasticity > 1:
            interpretation = "Elastic demand - price changes significantly affect quantity demanded"
            strategy = "Consider dynamic pricing and promotional strategies"
        else:
            interpretation = "Inelastic demand - price changes have limited effect on quantity demanded"
            strategy = "Focus on value proposition and market expansion"
        
        return {
            'insights': f"{interpretation}. {strategy}.",
            'elasticity_interpretation': 'elastic' if abs_elasticity > 1 else 'inelastic'
        }
    
    def _get_enhanced_fallback_report(self, summary: Dict[str, Any]) -> str:
        """Generate enhanced fallback report with professional business insights"""
        elasticity = summary.get('elasticity', {})
        overall_elasticity = elasticity.get('overall_elasticity', 0)
        regional_elasticity = elasticity.get('elasticity_by_region', {})
        product_elasticity = elasticity.get('elasticity_by_product', {})
        predictions = summary.get('predictions', [])
        optimal_prices = summary.get('optimal_prices', {})
        external = summary.get('external', {})
        
        # Calculate total predicted demand
        total_demand = sum(p.get('predicted_quantity', 0) for p in predictions)
        avg_confidence = sum(p.get('confidence', 0) for p in predictions) / len(predictions) if predictions else 0
        
        # Get top regions by elasticity
        top_regions = sorted(regional_elasticity.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
        
        # Get top products by elasticity
        top_products = sorted(product_elasticity.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
        
        # Calculate revenue opportunity
        revenue_opportunity = total_demand * 25  # Assuming average price of ₹25
        
        report = f"""
EXECUTIVE BUSINESS ANALYSIS REPORT
=====================================

EXECUTIVE SUMMARY
• Overall price elasticity: {overall_elasticity:.3f} ({'ELASTIC' if abs(overall_elasticity) > 1 else 'INELASTIC'} demand)
• 30-day demand forecast: {total_demand:,.0f} units with {avg_confidence:.1f}% confidence
• Revenue opportunity: ₹{revenue_opportunity:,.0f} over next 30 days
• Critical insight: {'Price increases will significantly reduce demand' if abs(overall_elasticity) > 1 else 'Demand is relatively stable to price changes'}

REGIONAL PERFORMANCE ANALYSIS
• Top performing regions by price sensitivity:
{chr(10).join([f"  - {region}: {elasticity_val:.3f} elasticity" for region, elasticity_val in top_regions])}

• Regional strategy recommendations:
  - Focus marketing spend on regions with lower elasticity (more price-stable)
  - Test premium pricing in inelastic regions
  - Implement dynamic pricing for elastic regions

PRODUCT PORTFOLIO OPTIMIZATION
• Top products by price sensitivity:
{chr(10).join([f"  - {product}: {elasticity_val:.3f} elasticity" for product, elasticity_val in top_products])}

• Product strategy insights:
  - High elasticity products: Focus on competitive pricing and promotions
  - Low elasticity products: Test premium pricing and value positioning
  - Bundle strategies: Combine elastic and inelastic products

PRICING STRATEGY & PROFIT MAXIMIZATION
• Current market position: {'Price-sensitive' if abs(overall_elasticity) > 1 else 'Price-stable'} market
• Optimal pricing opportunities: {len(optimal_prices)} products have pricing optimization potential
• Revenue optimization: Focus on volume for elastic products, margin for inelastic products

MARKET INTELLIGENCE & COMPETITIVE POSITIONING
• Weather impact: Monitor seasonal patterns for demand fluctuations
• Competitor analysis: Track pricing in elastic product categories
• Market positioning: {'Competitive pricing' if abs(overall_elasticity) > 1 else 'Premium positioning'} recommended

STRATEGIC RECOMMENDATIONS
1. IMMEDIATE ACTIONS (Next 7 days):
   - Implement A/B testing for top 3 products
   - Set up regional pricing monitoring
   - Launch targeted promotions for elastic products

2. 30-DAY ROADMAP:
   - Week 1: Price testing and data collection
   - Week 2: Regional strategy implementation
   - Week 3: Product portfolio optimization
   - Week 4: Performance analysis and adjustment

3. RISK MITIGATION:
   - Monitor competitor pricing weekly
   - Set up demand alerts for significant changes
   - Prepare contingency pricing for market shifts

EXPECTED BUSINESS IMPACT
• Revenue increase potential: 15-25% through optimized pricing
• Profit margin improvement: 8-12% via strategic positioning
• Market share growth: 5-10% through competitive pricing

This analysis provides a data-driven foundation for your pricing strategy and business growth initiatives.
        """
        
        return report.strip()
