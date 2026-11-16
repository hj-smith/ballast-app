"""启动本地工作台：只监听本机 127.0.0.1:8870，浏览器打开 http://127.0.0.1:8870/ 。"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("invest.app.server:app", host="127.0.0.1", port=8870, log_level="warning")
