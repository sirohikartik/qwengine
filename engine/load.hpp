#include <cstdio>
#include <cstring>
#include<sys/mman.h>
#include <iostream>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>

void show(const char* str) {

    std::cout<<str<<"\n";

}


void read(const char* path){

    if(!path) 
        show("Path not specified"); 

        int fd = open(path, O_RDONLY);
        if (fd < 0) {
            show("Error opening file");    
            return;
        }    
    
        struct stat s;
        int status = fstat (fd, & s);
        
        size_t size = s.st_size;

        char* f;

        f = (char *) mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
    
        if(f==MAP_FAILED) return;

        
        uint64_t header_len = 0;

        memcpy(&header_len,f ,sizeof(header_len));


        for(size_t i =8;i<8 + header_len;i++) {

            char c;
            c = f[i];
            putchar(c);

        }
   
        munmap(f,size);
        close(fd);
    
     
}


