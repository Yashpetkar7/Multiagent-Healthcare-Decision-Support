class DataAgent:
    def __init__(self, df):
        self.df = df

    def process(self):
        self.df = self.df.dropna()
        return self.df
