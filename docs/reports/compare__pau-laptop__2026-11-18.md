# Profile comparison

| trajectory                 | host          | os      | cpu                               | mode       | total   | speedup | peak RAM | import+startup | io     | preprocess | split  | train+predict | best score          |
|----------------------------|---------------|---------|-----------------------------------|------------|---------|---------|----------|----------------|--------|------------|--------|---------------|---------------------|
| spaceship_titanic_students | PortátilDePau | Windows | 12th Gen Intel(R) Core(TM) i (12) | subprocess | 168.8s  |         | 228 MB   |  43.6%         |   1.1% |  15.6%     |   0.0% |  38.2%        | 0.8126078453928448  |
| nyc_housing_students       | PortátilDePau | Windows | 12th Gen Intel(R) Core(TM) i (12) | subprocess | 1985.7s |         | 9,213 MB |   6.0%         |   9.4% |  82.6%     |   0.0% |   1.7%        | 0.6131019785601632  |
| nyc_taxi_students          | PortátilDePau | Windows | 12th Gen Intel(R) Core(TM) i (12) | subprocess | 3229.2s |         | 325 MB   |   2.3%         |   0.1% |   2.3%     |   0.0% |  95.3%        | 4.671133932918863   |
| house_price_students       | PortátilDePau | Windows | 12th Gen Intel(R) Core(TM) i (12) | subprocess | 944.1s  |         | 6,528 MB |   6.7%         |   6.0% |  35.7%     |   0.1% |  51.5%        | 0.20545466394364875 |
