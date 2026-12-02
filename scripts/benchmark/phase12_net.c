/* Host-memory TCP / one-WR-per-message RoCE benchmark. No network tuning.
 * A window completes only when the receiver acknowledges all payload bytes.
 * RDMA uses WRITE_WITH_IMM on the last WR to establish remote completion.
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <linux/tcp.h>
#include <netdb.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"failed %s:%d: %s: %s\n",__FILE__,__LINE__,#x,strerror(errno)); exit(2); } } while(0)
static double now(void) { struct timespec t; CHECK(!clock_gettime(CLOCK_MONOTONIC,&t)); return t.tv_sec+t.tv_nsec/1e9; }
static void io(int fd, void *p, size_t n, int write_it) {
    while(n) { ssize_t k=write_it?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0); if(k<0&&errno==EINTR)continue; CHECK(k>0); p=(char*)p+k;n-=k; }
}
static double cpu(struct rusage *r) {return r->ru_utime.tv_sec+r->ru_utime.tv_usec/1e6+r->ru_stime.tv_sec+r->ru_stime.tv_usec/1e6;}
struct endpoint {uint64_t addr; uint32_t rkey,qpn; union ibv_gid gid;};
struct rdma {struct ibv_context *ctx;struct ibv_pd *pd;struct ibv_cq *cq;struct ibv_qp *qp;struct ibv_mr *mr;struct endpoint remote;};
static void post_receive(struct rdma *r) {struct ibv_recv_wr w={.wr_id=77},*bad;CHECK(!ibv_post_recv(r->qp,&w,&bad));}
static void completions(struct rdma *r,int count) {double deadline=now()+60;while(count){struct ibv_wc w[32];int n=ibv_poll_cq(r->cq,32,w);CHECK(n>=0);for(int i=0;i<n;i++)CHECK(w[i].status==IBV_WC_SUCCESS);count-=n;CHECK(count>=0);CHECK(now()<deadline);}}
static void setup_rdma(struct rdma *r,void *buffer,size_t bytes,int depth,int fd,int server) {
    int n;struct ibv_device **dev=ibv_get_device_list(&n);CHECK(dev);struct ibv_device *chosen=NULL;
    for(int i=0;i<n;i++)if(!strcmp(ibv_get_device_name(dev[i]),"rocep202s0f0"))chosen=dev[i];CHECK(chosen);
    r->ctx=ibv_open_device(chosen);CHECK(r->ctx);ibv_free_device_list(dev);
    struct ibv_port_attr port;CHECK(!ibv_query_port(r->ctx,1,&port));CHECK(bytes/(size_t)depth<=port.max_msg_sz);
    r->pd=ibv_alloc_pd(r->ctx);CHECK(r->pd);r->mr=ibv_reg_mr(r->pd,buffer,bytes,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE);CHECK(r->mr);
    r->cq=ibv_create_cq(r->ctx,depth+8,NULL,NULL,0);CHECK(r->cq);
    struct ibv_qp_init_attr q={.send_cq=r->cq,.recv_cq=r->cq,.qp_type=IBV_QPT_RC,.cap={.max_send_wr=depth+1,.max_recv_wr=2,.max_send_sge=1,.max_recv_sge=1}};
    r->qp=ibv_create_qp(r->pd,&q);CHECK(r->qp);
    struct endpoint local={.addr=(uintptr_t)buffer,.rkey=r->mr->rkey,.qpn=r->qp->qp_num};CHECK(!ibv_query_gid(r->ctx,1,3,&local.gid));
    if(server){io(fd,&r->remote,sizeof(local),0);io(fd,&local,sizeof(local),1);}else{io(fd,&local,sizeof(local),1);io(fd,&r->remote,sizeof(local),0);}
    struct ibv_qp_attr a={.qp_state=IBV_QPS_INIT,.pkey_index=0,.port_num=1,.qp_access_flags=IBV_ACCESS_REMOTE_WRITE};
    CHECK(!ibv_modify_qp(r->qp,&a,IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS));
    memset(&a,0,sizeof(a));a.qp_state=IBV_QPS_RTR;a.path_mtu=port.active_mtu;a.dest_qp_num=r->remote.qpn;a.rq_psn=42;a.max_dest_rd_atomic=1;a.min_rnr_timer=12;
    a.ah_attr.is_global=1;a.ah_attr.port_num=1;a.ah_attr.grh.dgid=r->remote.gid;a.ah_attr.grh.sgid_index=3;a.ah_attr.grh.hop_limit=1;
    CHECK(!ibv_modify_qp(r->qp,&a,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER));
    memset(&a,0,sizeof(a));a.qp_state=IBV_QPS_RTS;a.timeout=14;a.retry_cnt=7;a.rnr_retry=7;a.sq_psn=42;a.max_rd_atomic=1;
    CHECK(!ibv_modify_qp(r->qp,&a,IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC));
    fprintf(stderr,"RDMA one_QP max_msg_sz=%u active_mtu_enum=%d depth=%d GID=3\n",port.max_msg_sz,port.active_mtu,depth);
    if(server)post_receive(r);
}
static void write_window(struct rdma *r,char *buf,size_t size,int depth) {
    struct ibv_sge sg[16];struct ibv_send_wr w[16],*bad;memset(w,0,sizeof(w));
    for(int i=0;i<depth;i++){sg[i]=(struct ibv_sge){.addr=(uintptr_t)(buf+i*size),.length=size,.lkey=r->mr->lkey};w[i].wr_id=i;w[i].next=i+1<depth?&w[i+1]:NULL;w[i].sg_list=&sg[i];w[i].num_sge=1;w[i].opcode=i+1==depth?IBV_WR_RDMA_WRITE_WITH_IMM:IBV_WR_RDMA_WRITE;w[i].imm_data=htonl(depth);w[i].send_flags=IBV_SEND_SIGNALED;w[i].wr.rdma.remote_addr=r->remote.addr+i*size;w[i].wr.rdma.rkey=r->remote.rkey;}
    CHECK(!ibv_post_send(r->qp,w,&bad));completions(r,depth);
}
int main(int argc,char **argv) {
    CHECK(argc==9);int server=!strcmp(argv[1],"server"),rdma=!strcmp(argv[2],"rdma");char *address=argv[3];int port=atoi(argv[4]);size_t size=strtoull(argv[5],NULL,10);int depth=atoi(argv[6]);double warm=atof(argv[7]),duration=atof(argv[8]);CHECK(depth==1||depth==16);CHECK(size<=UINT32_MAX);
    int fd=socket(AF_INET,SOCK_STREAM,0);CHECK(fd>=0);int one=1;CHECK(!setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one)));struct timeval timeout={.tv_sec=90};CHECK(!setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout)));CHECK(!setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout)));
    struct sockaddr_in a={.sin_family=AF_INET,.sin_port=htons(port)};CHECK(inet_pton(AF_INET,address,&a.sin_addr)==1);
    if(server){CHECK(!setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one)));CHECK(!bind(fd,(void*)&a,sizeof(a)));CHECK(!listen(fd,1));puts("LISTENING");fflush(stdout);int old=fd;fd=accept(fd,NULL,NULL);CHECK(fd>=0);close(old);CHECK(!setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one)));CHECK(!setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout)));CHECK(!setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout)));}else CHECK(!connect(fd,(void*)&a,sizeof(a)));
    size_t bytes=size*depth;char *buf;CHECK(!posix_memalign((void**)&buf,4096,bytes));memset(buf,server?0:0x5a,bytes);struct rdma r={0};if(rdma)setup_rdma(&r,buf,bytes,depth,fd,server);
    char command='R';uint64_t ack=bytes;struct rusage before,after;uint64_t windows=0;double begin=0,elapsed=0;int sndbuf,rcvbuf;socklen_t opt=sizeof(int);CHECK(!getsockopt(fd,SOL_SOCKET,SO_SNDBUF,&sndbuf,&opt));CHECK(!getsockopt(fd,SOL_SOCKET,SO_RCVBUF,&rcvbuf,&opt));
    if(server){io(fd,&command,1,1);for(;;){io(fd,&command,1,0);if(command=='X')break;if(command=='M'){getrusage(RUSAGE_SELF,&before);begin=now();windows=0;io(fd,&command,1,1);continue;}CHECK(command=='B');if(rdma){completions(&r,1);post_receive(&r);}else{for(int i=0;i<depth;i++)io(fd,buf+i*size,size,0);}io(fd,&ack,sizeof(ack),1);windows++;}elapsed=now()-begin;getrusage(RUSAGE_SELF,&after);int valid=1;for(size_t i=0;i<bytes;i++)if((unsigned char)buf[i]!=0x5a){valid=0;break;}io(fd,&valid,sizeof(valid),1);printf("RESULT {\"role\":\"receiver\",\"bytes\":%zu,\"depth\":%d,\"windows\":%llu,\"seconds\":%.9f,\"cpu_seconds\":%.9f,\"validated\":%s,\"sndbuf\":%d,\"rcvbuf\":%d}\n",size,depth,(unsigned long long)windows,elapsed,cpu(&after)-cpu(&before),valid?"true":"false",sndbuf,rcvbuf);CHECK(valid);
    }else{io(fd,&command,1,0);CHECK(command=='R');double *samples=malloc(1000000*sizeof(double));CHECK(samples);size_t count=0;for(int phase=0;phase<2;phase++){if(phase){command='M';io(fd,&command,1,1);io(fd,&command,1,0);CHECK(command=='M');getrusage(RUSAGE_SELF,&before);}begin=now();do{double t=now();command='B';io(fd,&command,1,1);if(rdma)write_window(&r,buf,size,depth);else for(int i=0;i<depth;i++)io(fd,buf+i*size,size,1);uint64_t received;io(fd,&received,sizeof(received),0);CHECK(received==bytes);if(phase){CHECK(count<1000000);samples[count++]=now()-t;}}while(now()-begin<(phase?duration:warm));if(phase){elapsed=now()-begin;getrusage(RUSAGE_SELF,&after);}}
    command='X';io(fd,&command,1,1);int valid;io(fd,&valid,sizeof(valid),0);CHECK(valid);struct tcp_info info;socklen_t len=sizeof(info);CHECK(!getsockopt(fd,IPPROTO_TCP,TCP_INFO,&info,&len));printf("RESULT {\"role\":\"sender\",\"bytes\":%zu,\"depth\":%d,\"windows\":%zu,\"seconds\":%.9f,\"payload_bytes\":%llu,\"goodput_gbps\":%.6f,\"cpu_seconds\":%.9f,\"validated\":true,\"sndbuf\":%d,\"rcvbuf\":%d,\"tcp_total_retrans\":%u,\"window_seconds\":[",size,depth,count,elapsed,(unsigned long long)(count*bytes),count*bytes*8./elapsed/1e9,cpu(&after)-cpu(&before),sndbuf,rcvbuf,info.tcpi_total_retrans);for(size_t i=0;i<count;i++)printf("%s%.9f",i?",":"",samples[i]);puts("]}");free(samples);}
    fflush(stdout);close(fd);if(rdma){CHECK(!ibv_destroy_qp(r.qp));CHECK(!ibv_destroy_cq(r.cq));CHECK(!ibv_dereg_mr(r.mr));CHECK(!ibv_dealloc_pd(r.pd));CHECK(!ibv_close_device(r.ctx));}free(buf);return 0;
}
