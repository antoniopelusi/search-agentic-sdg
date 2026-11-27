"""Test script to verify multi-format data source support."""

import json
import tempfile
from pathlib import Path

from search.creator.tools import create_database_tools, _detect_data_source_type


def test_detect_data_source_type():
    """Test data source type detection."""
    print("Testing data source type detection...")
    
    # Test with existing files
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        csv_path = f.name
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        json_path = f.name
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        jsonl_path = f.name
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    
    try:
        assert _detect_data_source_type(csv_path) == "csv", "CSV detection failed"
        assert _detect_data_source_type(json_path) == "json", "JSON detection failed"
        assert _detect_data_source_type(jsonl_path) == "jsonl", "JSONL detection failed"
        assert _detect_data_source_type(db_path) == "sqlite", "SQLite detection failed"
        print("✓ Data source type detection works correctly")
    finally:
        Path(csv_path).unlink()
        Path(json_path).unlink()
        Path(jsonl_path).unlink()
        Path(db_path).unlink()


def test_csv_tools():
    """Test tools with CSV data source."""
    print("\nTesting CSV data source...")
    
    # Create a test CSV file
    with tempfile.NamedTemporaryFile(mode='w', suffix=".csv", delete=False) as f:
        csv_path = f.name
        f.write("id,name,age,city\n")
        f.write("1,Alice,30,New York\n")
        f.write("2,Bob,25,Los Angeles\n")
        f.write("3,Charlie,35,Chicago\n")
    
    try:
        tools = create_database_tools(csv_path)
        print(f"  Created {len(tools)} tools")
        
        # Test list_tables
        list_tables = next(t for t in tools if t.name == "list_tables")
        tables = list_tables.invoke({})
        print(f"  Tables: {tables}")
        assert len(tables) > 0, "Should have at least one table"
        
        # Test get_schema
        get_schema = next(t for t in tools if t.name == "get_schema")
        schema = json.loads(get_schema.invoke({}))
        print(f"  Schema: {json.dumps(schema, indent=2)}")
        assert "tables" in schema, "Schema should have tables"
        
        # Test preview_data
        preview_data = next(t for t in tools if t.name == "preview_data")
        table_name = tables[0]
        preview = json.loads(preview_data.invoke({"table_name": table_name, "limit": 2}))
        print(f"  Preview: {json.dumps(preview, indent=2)}")
        assert preview["row_count"] == 2, "Should preview 2 rows"
        
        # Test get_column_distinct_values
        get_distinct = next(t for t in tools if t.name == "get_column_distinct_values")
        distinct = json.loads(get_distinct.invoke({"table_name": table_name, "column_name": "city"}))
        print(f"  Distinct values: {json.dumps(distinct, indent=2)}")
        assert len(distinct["distinct_values"]) == 3, "Should have 3 distinct cities"
        
        print("✓ CSV tools work correctly")
    finally:
        Path(csv_path).unlink()


def test_json_tools():
    """Test tools with JSON data source."""
    print("\nTesting JSON data source...")
    
    # Create a test JSON file
    data = [
        {"id": 1, "product": "Laptop", "price": 999.99},
        {"id": 2, "product": "Mouse", "price": 29.99},
        {"id": 3, "product": "Keyboard", "price": 79.99}
    ]
    
    with tempfile.NamedTemporaryFile(mode='w', suffix=".json", delete=False) as f:
        json_path = f.name
        json.dump(data, f)
    
    try:
        tools = create_database_tools(json_path)
        print(f"  Created {len(tools)} tools")
        
        # Test list_tables
        list_tables = next(t for t in tools if t.name == "list_tables")
        tables = list_tables.invoke({})
        print(f"  Tables: {tables}")
        
        # Test get_table_statistics
        get_stats = next(t for t in tools if t.name == "get_table_statistics")
        stats = json.loads(get_stats.invoke({"table_name": tables[0]}))
        print(f"  Statistics: {json.dumps(stats, indent=2)}")
        assert stats["row_count"] == 3, "Should have 3 rows"
        assert stats["column_count"] == 3, "Should have 3 columns"
        
        print("✓ JSON tools work correctly")
    finally:
        Path(json_path).unlink()


def test_jsonl_tools():
    """Test tools with JSONL data source."""
    print("\nTesting JSONL data source...")
    
    # Create a test JSONL file
    with tempfile.NamedTemporaryFile(mode='w', suffix=".jsonl", delete=False) as f:
        jsonl_path = f.name
        f.write('{"user": "alice", "score": 95}\n')
        f.write('{"user": "bob", "score": 87}\n')
        f.write('{"user": "charlie", "score": 92}\n')
    
    try:
        tools = create_database_tools(jsonl_path)
        print(f"  Created {len(tools)} tools")
        
        # Test get_column_types
        list_tables = next(t for t in tools if t.name == "list_tables")
        tables = list_tables.invoke({})
        
        get_types = next(t for t in tools if t.name == "get_column_types")
        types = json.loads(get_types.invoke({"table_name": tables[0]}))
        print(f"  Column types: {json.dumps(types, indent=2)}")
        assert "user" in types["column_types"], "Should have user column"
        assert "score" in types["column_types"], "Should have score column"
        
        print("✓ JSONL tools work correctly")
    finally:
        Path(jsonl_path).unlink()


if __name__ == "__main__":
    print("=" * 80)
    print("Testing Multi-Format Data Source Support")
    print("=" * 80)
    
    test_detect_data_source_type()
    test_csv_tools()
    test_json_tools()
    test_jsonl_tools()
    
    print("\n" + "=" * 80)
    print("All tests passed! ✓")
    print("=" * 80)

# Made with Bob
