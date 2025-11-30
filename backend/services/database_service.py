import mysql.connector as mysql
import uuid
from utils import variables

class DatabaseService:
    def __init__(self, db_path):
        self.db_path = db_path
        self.conn = None
        self.cursor = None
        self._connect()
    
    def _connect(self):
        """Lazy connection to database with retry logic"""
        try:
            self.conn = mysql.connect(
                host=variables["database_host"],
                port=variables.get("database_port", 3306),
                user=variables["database_user"],
                password=variables["database_password"],
                database=variables["database_name"],
                connection_timeout=5
            )
            self.cursor = self.conn.cursor()
            self.initialize_tables()
        except Exception as e:
            print(f"Warning: Could not connect to database: {e}")
            print("Backend will continue but database features will be disabled.")
            self.conn = None
            self.cursor = None
    
    def _ensure_connection(self):
        """Ensure database connection is available"""
        if self.conn is None or not self.conn.is_connected():
            self._connect()
        return self.conn is not None

    def __del__(self):
        if self.conn and self.conn.is_connected():
            self.conn.close()
    
    def create_input_table(self):
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS input (
                uuid CHAR(36) PRIMARY KEY,
                prompt TEXT
            )
            """
        )
        self.conn.commit()
    
    def create_output_table(self):
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS output (
                uuid CHAR(36) PRIMARY KEY,
                output TEXT,
                output_type TEXT,
                input_uuid CHAR(36),
                FOREIGN KEY (input_uuid) REFERENCES input(uuid)
            )
            """
        )
        self.conn.commit()
    
    def create_feedback_table(self):
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                uuid CHAR(36) PRIMARY KEY,
                feedback TEXT,
                feedback_type TEXT,
                output_uuid CHAR(36),
                FOREIGN KEY (output_uuid) REFERENCES output(uuid)
            )
            """
        )
        self.conn.commit()
    
    def initialize_tables(self):
        if self.cursor is None:
            return
        try:
            self.cursor.execute("SHOW TABLES")
            tables = self.cursor.fetchall()
            if not tables:
                self.create_input_table()
                self.create_output_table()
                self.create_feedback_table()
        except Exception as e:
            print(f"Warning: Could not initialize tables: {e}")
    
    def generate_uuid(self):
        return str(uuid.uuid4())
    
    def insert_input(self, prompt):
        if not self._ensure_connection():
            return self.generate_uuid()  # Return UUID even if DB not available
        uuid = self.generate_uuid()
        query = "INSERT INTO input (uuid, prompt) VALUES (%s, %s)"
        self.cursor.execute(query, (uuid, prompt))
        self.conn.commit()
        return uuid
    
    def insert_output(self, input_uuid, output, output_type):
        if not self._ensure_connection():
            return self.generate_uuid()  # Return UUID even if DB not available
        output_uuid = self.generate_uuid()
        query = "INSERT INTO output (uuid, output, output_type, input_uuid) VALUES (%s, %s, %s, %s)"
        self.cursor.execute(query, (output_uuid, output, output_type, input_uuid))
        self.conn.commit()
        return output_uuid
    
    def insert_feedback(self, output_uuid, feedback, feedback_type):
        if not self._ensure_connection():
            return self.generate_uuid()  # Return UUID even if DB not available
        feedback_uuid = self.generate_uuid()
        query = "INSERT INTO feedback (uuid, feedback, feedback_type, output_uuid) VALUES (%s, %s, %s, %s)"
        self.cursor.execute(query, (feedback_uuid, feedback, feedback_type, output_uuid))
        self.conn.commit()
        return feedback_uuid

    def get_output(self, output_uuid):
        if not self._ensure_connection():
            return None
        query = "SELECT output FROM output WHERE uuid = %s"
        self.cursor.execute(query, (output_uuid,))
        return self.cursor.fetchone()
    
    def get_input(self, input_uuid):
        if not self._ensure_connection():
            return None
        query = "SELECT prompt FROM input WHERE uuid = %s"
        self.cursor.execute(query, (input_uuid,))
        return self.cursor.fetchone()

    def get_random_input(self):
        if not self._ensure_connection():
            return None
        query = "SELECT * FROM input ORDER BY RAND() LIMIT 1"
        self.cursor.execute(query)
        return self.cursor.fetchone()
    
    def get_output_from_input(self, input_uuid):
        if not self._ensure_connection():
            return None
        query = "SELECT * FROM output WHERE input_uuid = %s"
        self.cursor.execute(query, (input_uuid,))
        return self.cursor.fetchone()
