DATABASE = "data/stock.db"
SQL_QUERY = """
    SELECT 
        e.day_id as Date, 
        e.open as Open, 
        e.close as Close, 
        e.min as Min, 
        e.max as Max
    FROM equities e
    JOIN companies c ON e.company_id = c.id
    WHERE c.name = '{}' AND e.open != 0.0
    ORDER BY e.day_id ASC
"""


