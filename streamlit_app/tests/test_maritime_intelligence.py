import unittest
import pandas as pd

from streamlit_app.maritime_intelligence import build_port_name_query, normalize_wikidata_ports


class MaritimePortCatalogueTests(unittest.TestCase):
    def test_normalizes_wikidata_coordinates_and_optional_fields(self):
        payload = {"results": {"bindings": [
            {"port": {"value": "http://www.wikidata.org/entity/Q123"},
             "portLabel": {"value": "Port of Singapore"},
             "countryLabel": {"value": "Singapore"},
             "coord": {"value": "Point(103.8 1.26)"},
             "unlocode": {"value": "SGSIN"}}
        ]}}
        frame = normalize_wikidata_ports(payload)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["UN/LOCODE"], "SGSIN")
        self.assertAlmostEqual(frame.iloc[0]["Latitude"], 1.26)
        self.assertAlmostEqual(frame.iloc[0]["Longitude"], 103.8)

    def test_rejects_invalid_and_out_of_range_coordinates(self):
        payload = {"results": {"bindings": [
            {"portLabel": {"value": "Bad point"}, "coord": {"value": "Point(400 100)"}},
            {"portLabel": {"value": "Missing point"}, "coord": {"value": "not-a-point"}},
        ]}}
        self.assertTrue(normalize_wikidata_ports(payload).empty)

    def test_deduplicates_duplicate_records(self):
        row = {"portLabel": {"value": "Port"}, "coord": {"value": "Point(10 20)"}}
        payload = {"results": {"bindings": [row, row]}}
        self.assertEqual(len(normalize_wikidata_ports(payload)), 1)

    def test_query_escapes_quotes_and_backslashes(self):
        query = build_port_name_query('Port "A" \\ East', 25)
        self.assertIn(chr(92) + '"A' + chr(92) + '"', query)
        self.assertIn(chr(92) * 2 + " East", query)
        self.assertTrue(query.endswith("LIMIT 25"))

    def test_query_validates_input_and_limit(self):
        with self.assertRaises(ValueError):
            build_port_name_query(" ")
        with self.assertRaises(ValueError):
            build_port_name_query("Singapore", 101)
        with self.assertRaises(ValueError):
            normalize_wikidata_ports({}, True)

    def test_geojson_uses_longitude_latitude_order_and_safe_properties(self):
        from streamlit_app.maritime_intelligence import ports_to_geojson
        frame = normalize_wikidata_ports({"results": {"bindings": [{
            "port": {"value": "https://www.wikidata.org/entity/Q123"},
            "portLabel": {"value": "Port of Singapore"},
            "countryLabel": {"value": "Singapore"},
            "coord": {"value": "Point(103.8 1.26)"},
            "unlocode": {"value": "SGSIN"}
        }]}})
        payload = ports_to_geojson(frame)
        self.assertEqual(payload["type"], "FeatureCollection")
        self.assertEqual(payload["features"][0]["geometry"]["coordinates"], [103.8, 1.26])
        self.assertEqual(payload["features"][0]["properties"]["unlocode"], "SGSIN")
        self.assertTrue(payload["features"][0]["properties"]["source_url"].startswith("https://www.wikidata.org/"))

    def test_geojson_rejects_missing_columns_and_unsafe_source_url(self):
        from streamlit_app.maritime_intelligence import ports_to_geojson
        with self.assertRaises(ValueError):
            ports_to_geojson(pd.DataFrame([{"Name": "Port"}]))
        row = {"Name": "Port", "Country": "", "UN/LOCODE": "", "Latitude": 1,
               "Longitude": 2, "Source": "Wikidata", "Wikidata URL": "javascript:alert(1)"}
        payload = ports_to_geojson(pd.DataFrame([row]))
        self.assertEqual(payload["features"][0]["properties"]["source_url"], "")

    def test_rejects_non_entity_urls(self):
        payload = {"results": {"bindings": [
            {"port": {"value": "javascript:alert(1)"}, "portLabel": {"value": "Harbour"},
             "coord": {"value": "Point(10 20)"}}
        ]}}
        frame = normalize_wikidata_ports(payload)
        self.assertEqual(frame.iloc[0]["Wikidata URL"], "")


if __name__ == "__main__":
    unittest.main()
