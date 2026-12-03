import sqlite3
import random
import shutil

from pathlib import Path

import pandas as pd

from tqdm import tqdm



# =========================================================
# Config
# =========================================================


SQLITE_ROOT = Path(
    "raw/sqlite"
)


OUTPUT_ROOT = Path(
    "documents_html"
)


RANDOM_SEED = 42



MAX_ROWS = 100



TABLE_RANGE = {

    "short":(
        3,
        5
    ),

    "medium":(
        6,
        8
    ),

    "long":(
        9,
        11
    )
}




# =========================================================
# 获取已有编号
# =========================================================

def get_existing_index(level):


    folder = (
        OUTPUT_ROOT
        /
        level
    )


    folder.mkdir(
        parents=True,
        exist_ok=True
    )


    max_id = -1


    for file in folder.glob(
        f"{level}_*.html"
    ):

        try:

            idx = int(
                file.stem.split("_")[-1]
            )

            max_id=max(
                max_id,
                idx
            )

        except:

            pass


    return max_id+1





# =========================================================
# sqlite tables
# =========================================================

def get_tables(db):


    conn = sqlite3.connect(
        db
    )


    cursor = conn.cursor()


    cursor.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type='table'
        """
    )


    tables=[
        x[0]
        for x in cursor.fetchall()
    ]


    conn.close()


    return tables





# =========================================================
# sqlite table读取
# =========================================================

def load_table(
        db,
        table
):

    try:


        conn = sqlite3.connect(
            db
        )


        df=pd.read_sql_query(

            f"""
            SELECT *
            FROM "{table}"
            LIMIT {MAX_ROWS}
            """,

            conn

        )


        conn.close()



        df=df.dropna(
            axis=0,
            how="all"
        )


        df=df.dropna(
            axis=1,
            how="all"
        )


        if df.shape[0]<2:
            return None


        if df.shape[1]<2:
            return None


        return df



    except Exception:

        return None





# =========================================================
# database -> tables
# =========================================================

def extract_database(db):


    tables=[]


    names=get_tables(
        db
    )


    for name in names:


        df=load_table(
            db,
            name
        )


        if df is not None:

            tables.append(
                (
                    name,
                    df
                )
            )


    return tables





# =========================================================
# HTML
# =========================================================


def dataframe_to_html(
        name,
        df
):


    return f"""

<div class="table-block">

{df.to_html(
    index=False,
    border=1
)}

</div>

"""





def build_html(
        tables,
        doc_id
):


    content=""


    for name,df in tables:

        content+=dataframe_to_html(
            name,
            df
        )



    return f"""

<!DOCTYPE html>

<html>

<head>

<meta charset="utf-8">


<title>
{doc_id}
</title>


<style>


body {{

font-family:
Arial;

margin:
40px;

}}



table {{

width:
100%;

border-collapse:
collapse;

font-size:
12px;

}}



td,th {{

border:
1px solid black;

padding:
4px;

}}



.table-block {{

margin-bottom:
50px;

}}



</style>


</head>


<body>


{content}


</body>


</html>

"""





# =========================================================
# 分类
# =========================================================

def classify(
        table_num
):


    for level,(low,high) in TABLE_RANGE.items():

        if low<=table_num<=high:

            return level


    return None





# =========================================================
# 合并不足数据库
# =========================================================

def generate_documents():


    databases=list(
        SQLITE_ROOT.glob(
            "**/*.sqlite"
        )
    )


    print(
        "sqlite count:",
        len(databases)
    )


    candidates={

        "short":[],
        "medium":[],
        "long":[]

    }



    for db in tqdm(
        databases,
        desc="Extract"
    ):


        tables=extract_database(
            db
        )


        if len(tables)==0:

            continue



        level=classify(
            len(tables)
        )


        if level:

            candidates[level].append(
                tables
            )


        else:

            # 放缓存
            candidates["short"].append(
                tables
            )



    print(
        {
            k:len(v)
            for k,v in candidates.items()
        }
    )



    # 输出

    for level,docs in candidates.items():


        start=get_existing_index(
            level
        )


        count=0


        buffer=[]


        for tables in docs:


            buffer.extend(
                tables
            )


            low,high=TABLE_RANGE[level]


            while len(buffer)>=low:


                take=random.randint(
                    low,
                    min(
                        high,
                        len(buffer)
                    )
                )


                selected=buffer[:take]


                buffer=buffer[take:]


                doc_id=f"{level}_{start:05d}"


                html=build_html(
                    selected,
                    doc_id
                )


                save=(
                    OUTPUT_ROOT
                    /
                    level
                    /
                    f"{doc_id}.html"
                )


                with open(
                    save,
                    "w",
                    encoding="utf-8"
                ) as f:

                    f.write(
                        html
                    )


                start+=1
                count+=1



        print(
            level,
            "generated:",
            count
        )





# =========================================================
# main
# =========================================================

def main():


    random.seed(
        RANDOM_SEED
    )


    generate_documents()



if __name__=="__main__":

    main()